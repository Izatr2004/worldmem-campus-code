"""Fit a loop-closed camera rotation to a handheld panorama and track every video frame."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from frames import rotation_step


def decode_native(movie,work,ffmpeg,ffprobe):
    work.mkdir(parents=True,exist_ok=True)
    probe = json.loads(subprocess.check_output([str(ffprobe),"-v","error","-select_streams","v:0",
        "-show_packets","-show_entries","packet=pts:stream=nb_frames,time_base,duration_ts","-of","json",str(movie)]))
    stream = probe["streams"][0]
    pts = sorted(int(row["pts"]) for row in probe["packets"])
    n = len(pts)
    if int(stream["nb_frames"])!=n or np.any(np.diff(pts)<=0):
        raise ValueError("Expected one unique presentation timestamp per native frame")
    rgb = np.lib.format.open_memmap(work/"raw.npy",mode="w+",dtype=np.uint8,shape=(n,360,640,3))
    gray = np.lib.format.open_memmap(work/"native-gray.npy",mode="w+",dtype=np.uint8,shape=(n,360,640))
    mapping = work/"decoded.txt"
    cmd = [str(ffmpeg),"-v","error","-nostdin","-y","-threads","4","-i",str(movie),"-map","0:v:0","-an","-sn",
           "-vf","scale=640:360:in_color_matrix=bt2020:flags=bicubic","-pix_fmt","rgb24","-threads","1",
           "-fps_mode","passthrough","-stats_enc_pre",str(mapping),"-stats_enc_pre_fmt","{ni} {ptsi} {tbi}",
           "-f","rawvideo","pipe:1"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as process:
        for i in range(n):
            buf=process.stdout.read(640*360*3)
            if len(buf)!=640*360*3:
                raise ValueError(f"Missing native frame {i}")
            rgb[i]=np.frombuffer(buf,np.uint8).reshape(360,640,3)
            gray[i]=cv2.cvtColor(rgb[i],cv2.COLOR_RGB2GRAY)
        if process.stdout.read(1) or process.wait():
            raise RuntimeError("Unexpected FFmpeg output")
    rgb.flush()
    gray.flush()
    decoded=[line.split() for line in mapping.read_text().splitlines()]
    if len(decoded)!=n or any((int(r[0]),int(r[1]),r[2])!=(i,pts[i],stream["time_base"]) for i,r in enumerate(decoded)):
        raise ValueError("Decoded RGB and source timestamps disagree")
    metadata=dict(pts=pts,frame_count=n,time_base=stream["time_base"],duration_ts=stream["duration_ts"])
    (work/"native.json").write_text(json.dumps(metadata)+"\n")


def rays(points, focal):
    return np.column_stack((points, np.full(len(points), focal)))


def camera_step(p, q, focal):
    a, b = rays(p, focal), rays(q, focal)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    step, _ = Rotation.align_vectors(a, b)
    return step.as_matrix()


def keyframe_geometry(gray, ids):
    detector = cv2.SIFT_create(nfeatures=1000, contrastThreshold=.025)
    features = [detector.detectAndCompute(gray[k], None) for k in ids]
    matcher = cv2.BFMatcher()
    h, w = gray.shape[1:]
    center = np.array([(w-1)/2, (h-1)/2])
    tests = set()
    for a in range(len(ids)):
        for gap in (1, 2, 4):
            if a+gap < len(ids):
                tests.add((a, a+gap))
        # A geographically closed circuit can revisit observations on the other
        # side of the clip. Test sparse nonlocal pairs without presuming a match.
        if a % 3 == 0:
            tests.update((a, b) for b in range(a+8, len(ids), 4))
        if a < 5:
            tests.update((a, b) for b in range(len(ids)-7, len(ids)))
    edges = []
    sequential = {}
    rng = np.random.default_rng(31)
    for a, b in sorted(tests):
        ka, da = features[a]
        kb, db = features[b]
        good = [s for s, t in matcher.knnMatch(da, db, k=2) if s.distance < .74*t.distance]
        if len(good) < 16:
            continue
        p = np.float32([ka[m.queryIdx].pt for m in good])
        q = np.float32([kb[m.trainIdx].pt for m in good])
        hom, mask = cv2.findHomography(p, q, cv2.RANSAC, 2.1, maxIters=1500)
        if hom is None or mask.sum() < 15 or mask.mean() < .29:
            continue
        valid = mask.ravel().astype(bool)
        p, q = p[valid]-center, q[valid]-center
        if np.ptp(p[:, 0]) < 45 or np.ptp(p[:, 1]) < 34:
            continue
        if len(p) > 38:
            pick = rng.choice(len(p), 38, replace=False)
            p, q = p[pick], q[pick]
        edges.append((a, b, p, q))
        if b == a+1:
            sequential[a] = (p, q)
    if len(sequential) != len(ids)-1:
        raise ValueError(f"Missing adjacent keyframe matches: {set(range(len(ids)-1))-sequential.keys()}")
    def chain(focal):
        result = [np.eye(3)]
        for i in range(len(ids)-1):
            result.append(result[-1] @ camera_step(*sequential[i], focal))
        return np.stack(result)

    loops = [e for e in edges if e[0] < len(ids)//8 and e[1] > len(ids)*7//8]
    if len(loops) < 4:
        raise ValueError("Too few matches between the opening and the revisited street view")

    def loop_error(focal):
        rr = chain(focal)
        error = [Rotation.from_matrix(camera_step(p,q,focal).T @ rr[a].T @ rr[b]).magnitude()
                 for a,b,p,q in loops]
        return np.median(error)

    grid = np.linspace(w*.44,w*1.45,41)
    best = int(np.argmin([loop_error(f) for f in grid]))
    fit = minimize_scalar(loop_error, method="bounded",
                          bounds=(grid[max(0,best-1)],grid[min(len(grid)-1,best+1)]))
    focal = fit.x
    initial = chain(focal)
    # Repetitive windows/slats can produce very convincing planar matches across
    # unrelated headings. Reject those before perspective projection in the optimizer.
    consistent = []
    for a,b,p,q in edges:
        cam = rays(p,focal) @ initial[a].T @ initial[b]
        if np.min(cam[:,2]) <= 0:
            continue
        err = np.median(np.linalg.norm(cam[:,:2]*(focal/cam[:,2:])-q,axis=1))
        if err < 28 or b==a+1:
            consistent.append((a,b,p,q))
    print("Loop-calibrated focal",focal,"closure error (deg)",np.degrees(fit.fun),
          "retained edges",len(consistent),"of",len(edges),flush=True)
    edges = consistent
    init = np.r_[np.log(focal), Rotation.from_matrix(initial[1:]).as_rotvec().ravel()]
    first = np.concatenate([np.full(len(p), a) for a,b,p,q in edges])
    second = np.concatenate([np.full(len(p), b) for a,b,p,q in edges])
    pa, pb = (np.concatenate([e[j] for e in edges]) for j in (2, 3))
    rows = 2*np.arange(len(pa))
    pattern = lil_matrix((2*len(pa), len(init)), dtype=np.uint8)
    pattern[:, 0] = 1
    for nodes in (first, second):
        use = nodes > 0
        col = 1+3*(nodes[use]-1)
        for k in range(3):
            pattern[rows[use], col+k] = 1
            pattern[rows[use]+1, col+k] = 1

    def unpack(x):
        return np.exp(x[0]), np.concatenate(([np.eye(3)], Rotation.from_rotvec(x[1:].reshape(-1,3)).as_matrix()))

    def residual(x):
        f, rot = unpack(x)
        world = np.einsum("nij,nj->ni", rot[first], rays(pa, f))
        cam = np.einsum("nji,nj->ni", rot[second], world)
        return (cam[:, :2] * (f/cam[:, 2:]) - pb).ravel()

    bounds = (np.r_[np.log(focal*.85), np.full(len(init)-1,-np.inf)],
              np.r_[np.log(focal*1.15), np.full(len(init)-1,np.inf)])
    sol = least_squares(residual, init, jac_sparsity=pattern.tocsr(), bounds=bounds, loss="soft_l1",
                        x_scale="jac", f_scale=1.5, ftol=1e-6, max_nfev=120)
    fitted_focal, fitted = unpack(sol.x)
    errors = np.linalg.norm(residual(sol.x).reshape(-1,2), axis=1)
    report = dict(keyframes=len(ids), matched_pairs=len(edges), matched_points=len(pa),
                  nonlocal_pairs=sum(b-a>7 for a,b,p,q in edges), median_reprojection_error_px=float(np.median(errors)),
                  p90_reprojection_error_px=float(np.percentile(errors,90)), focal_length_px=fitted_focal)
    print(report, flush=True)
    return fitted_focal, fitted, report


def estimate(work):
    gray = np.load(work/"native-gray.npy", mmap_mode="r")
    meta = json.loads((work/"native.json").read_text())
    times = np.asarray(meta["pts"], dtype=float)
    ids = np.unique(np.r_[np.arange(0, len(gray), 16), len(gray)-1])
    f, anchors, report = keyframe_geometry(gray, ids)
    h, w = gray.shape[1:]
    K = np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]])
    small = (w//2,h//2)
    small_K = K.copy()
    small_K[:2] *= .5
    inv = np.linalg.inv(small_K)
    cameras = np.empty((len(gray),3,3))
    support = []
    previous = cv2.resize(gray[0], small, interpolation=cv2.INTER_AREA)
    for n, (left, right) in enumerate(zip(ids,ids[1:])):
        cameras[left] = anchors[n]
        for i in range(left+1,right+1):
            current = cv2.resize(gray[i], small, interpolation=cv2.INTER_AREA)
            step, num = rotation_step(previous,current,inv)
            cameras[i] = cameras[i-1] @ step
            support.append(num)
            previous = current
        correction = Rotation.from_matrix(anchors[n+1] @ cameras[right].T).as_rotvec()
        fraction = (times[left+1:right+1]-times[left])/(times[right]-times[left])
        cameras[left+1:right+1] = Rotation.from_rotvec(fraction[:,None]*correction).as_matrix() @ cameras[left+1:right+1]
    cameras[-1] = anchors[-1]
    cameras = cameras[-1].T @ cameras
    forward = cameras[:,:,2]
    yaw = np.degrees(np.unwrap(np.arctan2(forward[:,0],forward[:,2])))
    pitch = np.degrees(np.arctan2(forward[:,1],np.hypot(forward[:,0],forward[:,2])))
    poses = np.zeros((len(gray),5),dtype=np.float32)
    # WorldMem's turn-right command reduces game yaw. Image coordinates grow to the right.
    poses[:,3] = pitch % 360
    poses[:,4] = (-yaw) % 360
    poses[-1] = 0
    np.savez(work/"camera.npz", K=K, rotations=cameras, observed_poses=poses, physical_yaw_deg=yaw,
             keyframe_indices=ids, pair_inliers=np.array(support))
    report.update(physical_yaw_span_deg=float(np.ptp(yaw)), start_to_end_turn_deg=float(yaw[-1]-yaw[0]),
                  min_pair_inliers=min(support), median_pair_inliers=float(np.median(support)),
                  pitch_range_deg=[float(pitch.min()),float(pitch.max())])
    (work/"geometry.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--movie", type=Path, help="Decode the native HLG phone video before estimating rotations")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    cv2.setNumThreads(2)
    args=p.parse_args()
    if args.movie:
        decode_native(args.movie,args.work,args.ffmpeg,args.ffprobe)
    estimate(args.work)
