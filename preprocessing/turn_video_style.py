"""Build native-rate Minecraft inputs for a single-center panorama from registered style views."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from frames import phone_rgb


def prepare(work, out):
    raw = np.load(work/"raw.npy",mmap_mode="r")
    yaw = np.load(work/"camera.npz")["physical_yaw_deg"]
    meta = json.loads((work/"native.json").read_text())
    timebase = Fraction(meta["time_base"])
    directory = out/"style"
    directory.mkdir(parents=True,exist_ok=True)
    indices = [len(raw)-1]
    for angle in np.arange(1,17)*360/17:
        error = np.abs((yaw-angle+180)%360-180)
        close = np.flatnonzero(error < error.min()+.35)
        indices.append(int(close[len(close)//2]))
    if len(set(indices)) != 17:
        raise ValueError("The captured sweep does not cover the requested style headings")
    records = []
    for slot, i in enumerate(indices):
        photo = Image.fromarray(phone_rgb(raw[i]))
        records.append(dict(slot=slot,native_index=i,physical_yaw_deg=float(yaw[i]%360),
                            capture_time_s=float(meta["pts"][i]*timebase)))
        if slot == 0:
            photo.save(out/"source-seed.png")
            continue
        if slot % 4 == 1:
            sheet = Image.new("RGB",(1280,720))
        row, col = divmod((slot-1)%4,2)
        sheet.paste(photo,(col*640,row*360))
        if slot % 4 == 0:
            sheet.save(directory/f"photo-sheet-{slot//4}.png")
    Image.fromarray(phone_rgb(raw[0])).save(directory/"first-photo.png")
    records.append(dict(slot=len(records),native_index=0,physical_yaw_deg=float(yaw[0]%360),
                        capture_time_s=float(meta["pts"][0]*timebase),single="first-environment.png"))
    (directory/"anchors.json").write_text(json.dumps(records,indent=2)+"\n")


def appearance(directory, records):
    def scaled(image):
        return np.asarray(image.convert("RGB").resize((640,360),Image.Resampling.LANCZOS))
    with Image.open(directory/"seed-environment.png") as image:
        views = [scaled(image)]
    for sheet in range(1,(len(records)-1)//4+1):
        with Image.open(directory/f"styled-sheet-{sheet}.png") as image:
            w,h = image.size
            if abs(w/h-16/9) > .10:
                raise ValueError(f"Unexpected sheet aspect ratio at sheet {sheet}: {image.size}")
            for row in range(2):
                for col in range(2):
                    tile = image.crop((round(col*w/2)+1,round(row*h/2)+1,
                                       round((col+1)*w/2)-1,round((row+1)*h/2)-1))
                    views.append(scaled(tile))
    for row in records:
        if "single" in row:
            with Image.open(directory/row["single"]) as image:
                views.append(scaled(image))
    if len(views)!=len(records):
        raise ValueError("Incomplete style anchor set")
    return views


def xy_grid(w,h):
    y,x=np.mgrid[:h,:w].astype(np.float32)
    return np.stack((x,y),-1)


def render(work, out):
    directory = out/"style"
    records = json.loads((directory/"anchors.json").read_text())
    donors = np.array([row["native_index"] for row in records])
    env = appearance(directory,records)
    overlay_path = directory/"gameplay-overlay.png"
    if overlay_path.exists():
        overlay = np.asarray(Image.open(overlay_path).convert("RGBA"))
        foreground,mask = overlay[:,:,:3], overlay[:,:,3]>0
    else:
        foreground = np.zeros((360,640,3),np.uint8)
        mask = np.zeros((360,640),bool)
    meta = json.loads((work/"native.json").read_text())
    camera = np.load(work/"camera.npz")
    rr, poses, K = camera["rotations"],camera["observed_poses"],camera["K"]
    inv_K = np.linalg.inv(K)
    gray = np.load(work/"native-gray.npy",mmap_mode="r")
    n = len(meta["pts"])
    assert len(rr)==len(poses)==len(gray)==n
    full_grid = xy_grid(640,360)
    half_grid = xy_grid(320,180)
    half = np.diag([.5,.5,1.])
    double = np.diag([2.,2.,1.])
    donor_grays = [cv2.resize(gray[k],(320,180),interpolation=cv2.INTER_AREA) for k in donors]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    target = out/"input-frames"
    target.mkdir(exist_ok=True)
    tb = Fraction(meta["time_base"])
    rows, hashes = [], []
    for i, rotation in enumerate(rr):
        distances = np.degrees(np.arccos(np.clip(rr[donors,:,2] @ rotation[:,2],-1,1)))
        order = np.argsort(distances)[:5]
        current = cv2.resize(gray[i],(320,180),interpolation=cv2.INTER_AREA)
        weighted = np.zeros((360,640,3),np.float32)
        total = np.zeros((360,640),np.float32)
        if i in donors:
            picked = int(np.flatnonzero(donors==i)[0])
            result = env[picked].copy()
            coverage = 1.
            supporting = [i]
        else:
            # Project each nearby direction into the real camera. Measure remaining
            # parallax from that frame's actual pixels before sampling the style.
            for rank,k in enumerate(order):
                H = K @ rr[donors[k]].T @ rotation @ inv_K
                small_H = half @ H @ double
                initial = cv2.perspectiveTransform(half_grid,small_H)
                projected = cv2.remap(donor_grays[k],initial,None,cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT_101)
                residual = np.clip(flow.calc(current,projected,None),-6.,6.)
                residual = cv2.GaussianBlur(residual,(5,5),1)
                adjusted = cv2.perspectiveTransform(half_grid+residual,small_H)
                aligned = cv2.remap(donor_grays[k],adjusted,None,cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
                difference = cv2.GaussianBlur(cv2.absdiff(current,aligned),(7,7),0).astype(np.float32)
                xy = cv2.perspectiveTransform(full_grid,H)+2*cv2.resize(adjusted-initial,(640,360))
                warped = cv2.remap(env[k],xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                if rank==0:
                    fallback = warped
                x,y = adjusted[:,:,0],adjusted[:,:,1]
                margin = np.minimum(np.minimum(x,319-x),np.minimum(y,179-y))
                weight = np.clip(margin/5,0,1)*np.exp(-difference/33.)
                # Choose material in world coordinates: a given ray keeps the
                # same central donor as the camera pans. Narrow seams prevent
                # double exposures from two slightly different block layouts.
                ray_angle = np.degrees(np.arctan((x-(K[0,2]/2))/(K[0,0]/2)))
                weight *= np.exp(-np.square(ray_angle)/(2*4.2**2))
                weight = cv2.resize(weight,(640,360))
                weighted += warped*weight[:,:,None]
                total += weight
            ok = total>1e-5
            result = np.rint(weighted/np.maximum(total[:,:,None],1e-5)).clip(0,255).astype(np.uint8)
            result[~ok] = fallback[~ok]
            direct = max(0.,1-distances[order[0]]/5.)**2
            if direct:
                result = cv2.addWeighted(result,1-direct,fallback,direct,0)
            coverage = float(ok.mean())
            supporting = donors[order].tolist()
        result[mask] = foreground[mask]
        # Minecraft's central crosshair inverts the background for contrast.
        center_mask = np.zeros((9,9),bool)
        center_mask[4,:] = True
        center_mask[:,4] = True
        center = result[176:185,316:325]
        center[center_mask] = 255-center[center_mask]
        image_path = target/f"{i:04d}.png"
        if not cv2.imwrite(str(image_path),cv2.cvtColor(result,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,2]):
            raise OSError(image_path)
        hashes.append(hashlib.sha256(result.tobytes()).hexdigest())
        p = meta["pts"][i]
        rows.append(dict(bank_index=i,source_frame_index=i,source_pts=p,source_time_s=float(p*tb),
                         tick_10hz=float((p-meta["pts"][0])*tb*10),pose=poses[i].tolist(),
                         input=f"input-frames/{i:04d}.png",style_anchor_native_indices=supporting,
                         image_support_fraction=round(coverage,5)))
        if (i+1)%150==0:
            print("Converted",i+1,"of",n,flush=True)
    if len(list(target.glob("*.png")))!=n:
        raise ValueError("Converted frame directory has an unexpected count")
    (out/"seed.png").write_bytes((target/f"{n-1:04d}.png").read_bytes())
    (out/"input-frame-sha256.txt").write_text("".join(f"{i:04d} {s}\n" for i,s in enumerate(hashes)))
    bank=dict(source="camera sweep",selected_views=n,source_time_base=str(tb),duration_ticks=meta["duration_ts"],
              seed_time_s=rows[-1]["source_time_s"],anchor_frame_indices=donors.tolist(),
              observed_actions="Unknown phone controls represented by zero action vectors",
              pose_axes=["x","y","z","pitch_deg","yaw_deg"],geometry=json.loads((work/"geometry.json").read_text()),
              trajectory="Common optical center, loop-closed image-tracked orientation, last view at origin",
              views=rows)
    stage = out/"bank.partial.json"
    stage.write_text(json.dumps(bank,indent=2)+"\n")
    stage.replace(out/"bank.json")
    print(n,"inputs written; distinct pixel hashes",len(set(hashes)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("operation",choices=["prepare","render"])
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.operation == "prepare":
        prepare(args.work,args.output)
    else:
        render(args.work,args.output)
