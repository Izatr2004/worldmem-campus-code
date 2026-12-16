"""Decode the five-minute capture and select Minecraft style references across its full duration."""
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

from frames import phone_rgb

OUT = Path(os.getenv("WALK_WORK", "walk-input"))
FF = Path(shutil.which("ffmpeg") or "ffmpeg").parent
MOVIE = Path(os.getenv("WALK_MOVIE", "walk.mov"))
PHOTO = OUT / "photos"
STYLE = OUT / "style"


def dump(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def photo(i):
    return PHOTO / f"{i:05}.png"


def decode():
    PHOTO.mkdir(parents=True, exist_ok=True)
    STYLE.mkdir(parents=True, exist_ok=True)
    info=json.loads(subprocess.check_output([str(FF/"ffprobe"),"-v","error","-select_streams","v:0",
              "-show_entries","packet=pts:stream=nb_frames,width,height,time_base,duration","-of","json",str(MOVIE)]))
    stream,=info["streams"]
    pts=sorted(int(row["pts"]) for row in info["packets"])
    n=len(pts)
    assert n==int(stream["nb_frames"])>=615 and np.all(np.diff(pts)>0)
    ids=sorted({*range(0,n,15),n-7,n-4,n-1})
    # ffmpeg decodes the complete HEVC stream. Keep 2 Hz color for SfM, plus
    # three 10 Hz ending views for the WorldMem local temporal context.
    select=f"select='not(mod(n,15))+eq(n,{n-7})+eq(n,{n-4})+eq(n,{n-1})'"
    cmd=[str(FF/"ffmpeg"),"-nostdin","-v","error","-threads","6","-i",str(MOVIE),
         "-map","0:v:0","-an","-vf",select+",scale=640:360:in_color_matrix=bt2020:flags=bicubic",
         "-fps_mode","passthrough","-threads","1","-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as process:
        for i in ids:
            buf=process.stdout.read(640*360*3)
            assert len(buf)==640*360*3, i
            rgb=phone_rgb(np.frombuffer(buf,np.uint8).reshape(360,640,3))
            assert cv2.imwrite(str(photo(i)),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,2])
        assert not process.stdout.read(1) and process.wait()==0
    dump(OUT/"capture.json",dict(source=MOVIE.name,duration_seconds=float(stream["duration"]),
             native_frame_count=n,time_base=stream["time_base"],pts=pts,geometry_ids=ids))
    print("Decoded",n,"native frames, retained",len(ids),"geometry views",flush=True)


def choose():
    meta=json.loads((OUT/"capture.json").read_text())
    ids=np.array(meta["geometry_ids"])
    # Spatial color and edge descriptors prioritize different headings and
    # locations. Enforce coverage of each 30-second portion before filling
    # gaps by farthest-point selection, with extra nearby end-of-clip views.
    features=[]
    for i in ids:
        bgr=cv2.imread(str(photo(i)))
        lab=cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        base=cv2.resize(lab,(16,9),interpolation=cv2.INTER_AREA).astype(np.float32)
        base[...,1:] *= 1.5
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        edge=cv2.resize(cv2.Canny(gray,70,155),(16,9),interpolation=cv2.INTER_AREA).astype(np.float32)*.7
        features.append(np.concatenate((base.reshape(-1),edge.reshape(-1))))
    f=np.stack(features)
    distances=np.maximum(0,np.sum(f*f,1)[:,None]+np.sum(f*f,1)[None,:]-2*f@f.T)/f.shape[1]
    picked=[len(ids)-1,0]
    for segment in np.array_split(np.arange(len(ids)-2),10):
        picked.append(int(segment[np.argmax(distances[segment][:,picked].min(1))]))
    for segment in (np.where(ids>=len(meta["pts"])-1500)[0],)*5:
        picked.append(int(segment[np.argmax(distances[segment][:,picked].min(1))]))
    while len(picked)<41:
        dist=distances[:,picked].min(1)
        dist[picked]=-1
        picked.append(int(np.argmax(dist)))
    anchor_ids=[int(ids[-1]),*sorted(int(ids[j]) for j in picked if j!=len(ids)-1)]
    assert len(set(anchor_ids))==len(anchor_ids)==41
    Image.open(photo(anchor_ids[0])).save(OUT/"original-seed.png")
    for k in range(10):
        sheet=Image.new("RGB",(1280,720))
        for j,i in enumerate(anchor_ids[1+4*k:5+4*k]):
            with Image.open(photo(i)) as im: sheet.paste(im,((j%2)*640,(j//2)*360))
        sheet.save(STYLE/f"photo-{k+1:02}.png")
    tb=Fraction(meta["time_base"])
    dump(STYLE/"anchors.json",[dict(source_frame=i,time_s=float(meta["pts"][i]*tb)) for i in anchor_ids])
    print("Prepared 41 references",flush=True)


if __name__=="__main__":
    cv2.setNumThreads(2)
    if not (OUT/"capture.json").exists(): decode()
    choose()
