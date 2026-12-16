"""Propagate the Minecraft observations onto every native frame and retain the source presentation times."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import threading
import cv2
import numpy as np
from PIL import Image
from prepare import FF, MOVIE, OUT, dump
from convert_views import COLOR, GRID, FULL, OVERLAY, overlay

thread=threading.local()


def native_intervals():
    """Return the presentation times and a lossless renderer for each source interval."""
    cv2.setNumThreads(1)
    capture=json.loads((OUT/"capture.json").read_text())
    pts=np.array(capture["pts"]); n=len(pts)
    ids=capture["geometry_ids"]
    gray_path=OUT/"native-320-gray.npy"
    if not gray_path.exists():
        tmp=gray_path.with_suffix(".partial")
        buffer=np.lib.format.open_memmap(tmp,"w+",np.uint8,(n,180,320))
        cmd=[str(FF/"ffmpeg"),"-v","error","-nostdin","-threads","5","-i",str(MOVIE),"-an",
             "-vf","scale=320:180:flags=area","-threads","1","-pix_fmt","gray","-fps_mode","passthrough","-f","rawvideo","pipe:1"]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
            for i in range(n):
                page=proc.stdout.read(320*180)
                assert len(page)==320*180
                buffer[i]=np.frombuffer(page,np.uint8).reshape(180,320)
            assert not proc.stdout.read(1) and proc.wait()==0
        buffer.flush(); del buffer
        tmp.replace(gray_path)
    gray=np.load(gray_path,mmap_mode="r")
    if OVERLAY.is_file():
        with Image.open(OVERLAY) as im: overlay.rgba=np.asarray(im.convert("RGBA"))
    else:
        overlay.rgba=np.zeros((360,640,4),np.uint8)
    index=list(zip(ids[:-1],ids[1:]))+[(ids[-1],n)]
    def interval(bounds):
        left,right=bounds
        if not hasattr(thread,"flow"): thread.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        with Image.open(COLOR/f"{left:05}.png") as im: a=np.asarray(im.convert("RGB"))
        ans=[overlay(a)]
        if right-left==1: return ans
        with Image.open(COLOR/f"{right:05}.png") as im: b=np.asarray(im.convert("RGB"))
        for i in range(left+1,right):
            time=(pts[i]-pts[left])/(pts[right]-pts[left])
            warped=[]; weights=[]
            for j,style,w in ((left,a,(1-time)**1.8),(right,b,time**1.8)):
                flow=thread.flow.calc(gray[i],gray[j],None)
                xy=GRID+flow
                ref=cv2.remap(gray[j],xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                err=cv2.GaussianBlur(cv2.absdiff(gray[i],ref),(7,7),1.5)
                margin=np.minimum.reduce([xy[:,:,0],319-xy[:,:,0],xy[:,:,1],179-xy[:,:,1]])
                weights.append(w*(.002+np.exp(-err.astype(np.float32)/14)*np.clip(margin/3,0,1)))
                full=FULL+2*cv2.resize(flow,(640,360))
                warped.append(cv2.remap(style,full,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101))
            alpha=cv2.resize(weights[1]/(weights[1]+weights[0]),(640,360))[:,:,None]
            rgb=np.rint(warped[0]*(1-alpha)+warped[1]*alpha).clip(0,255).astype(np.uint8)
            ans.append(overlay(rgb))
        return ans
    return pts,index,interval


def main():
    pts,index,interval=native_intervals()
    # Preserve one-tick duration variations and the exact last timestamp.
    expr="20*N"+"".join(f"{int(v-20):+}*gte(N,{j+1})" for j,v in enumerate(np.diff(pts)) if v!=20)
    tmp=OUT/"converted-full.partial.mp4"
    cmd=[str(FF/"ffmpeg"),"-nostdin","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","640x360",
         "-framerate","30","-i","pipe:0","-vf",f"settb=1/600,setpts='{expr}'","-fps_mode","passthrough",
         "-enc_time_base","1:600","-video_track_timescale","600","-c:v","libx264","-threads","4","-preset","veryfast",
         "-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with ThreadPoolExecutor(max_workers=7) as pool, subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
        pending=deque()
        for j,bounds in enumerate(index):
            pending.append(pool.submit(interval,bounds))
            if len(pending)>=11:
                for rgb in pending.popleft().result(): video.stdin.write(rgb.tobytes())
            if (j+1)%100==0: print("Full conversion",j+1,"/",len(index),flush=True)
        while pending:
            for rgb in pending.popleft().result(): video.stdin.write(rgb.tobytes())
        video.stdin.close()
        if video.wait(): raise RuntimeError("Could not encode the converted capture")
    finish()


def finish():
    capture=json.loads((OUT/"capture.json").read_text())
    pts=capture["pts"]; n=len(pts); ids=capture["geometry_ids"]
    tmp=OUT/"converted-timed.partial.mp4"
    # The VFR rawvideo encoder marks the terminal packet as one 1/600 tick.
    # Restore its source exposure duration while preserving every PTS/DTS.
    subprocess.run([str(FF/"ffmpeg"),"-nostdin","-v","error","-y","-copyts","-i",str(OUT/"converted-full.partial.mp4"),
      "-map","0:v:0","-c:v","copy","-bsf:v","setts=pts=PTS:dts=DTS:duration=20","-video_track_timescale","600",
      "-avoid_negative_ts","disabled","-movflags","+faststart",str(tmp)],check=True)
    result=json.loads(subprocess.check_output([str(FF/"ffprobe"),"-v","error","-select_streams","v:0",
          "-show_entries","packet=pts:stream=nb_frames,duration,time_base,width,height","-of","json",str(tmp)]))
    np.testing.assert_array_equal(sorted(int(p["pts"]) for p in result["packets"]),pts)
    stream=result["streams"][0]
    assert int(stream["nb_frames"])==n and stream["time_base"]=="1/600" and abs(float(stream["duration"])-float(capture["duration_seconds"]))<.002
    dump(OUT/"full-conversion-check.json",dict(stream=stream,all_native_presentation_timestamps_match=True,
                    direct_converted_views=len(ids),source_frame_count=n))
    tmp.replace(OUT/"translated.mp4")
    print("Verified all",n,"frames and timestamps",flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--finish-existing"]: finish()
    else: main()
