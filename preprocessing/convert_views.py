"""Register image-generated Minecraft materials to photographed views across the full route."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import cv2
import numpy as np
from PIL import Image
from prepare import OUT, STYLE, photo, dump

COLOR=OUT/"converted-2hz"
OVERLAY=STYLE/"gameplay-overlay.png"
YY,XX=np.mgrid[:180,:320].astype(np.float32)
GRID=np.stack((XX,YY),-1)
FULL=np.stack(np.meshgrid(np.arange(640,dtype=np.float32),np.arange(360,dtype=np.float32)),-1)
thread=threading.local()


def overlay(rgb):
    rgba=overlay.rgba
    out=rgb.copy()
    sel=rgba[:,:,3]>0
    out[sel]=rgba[:,:,:3][sel]
    patch=out[176:185,316:325]; old=patch.copy()
    patch[4,:]=255-old[4,:]; patch[:,4]=255-old[:,4]
    return out


def anchors():
    anchors=[r["source_frame"] for r in json.loads((STYLE/"anchors.json").read_text())]
    with Image.open(STYLE/"seed-environment.png") as im:
        images=[np.asarray(im.convert("RGB").resize((640,360),Image.Resampling.LANCZOS))]
    for k in range(1,11):
        with Image.open(STYLE/f"styled-{k:02}.png") as im:
            w,h=im.size
            assert abs(w/h-16/9)<.06
            for j in range(4):
                x,y=j%2,j//2
                tile=im.crop((round(x*w/2)+1,round(y*h/2)+1,round((x+1)*w/2)-1,round((y+1)*h/2)-1))
                images.append(np.asarray(tile.convert("RGB").resize((640,360),Image.Resampling.LANCZOS)))
    return anchors,images


def fields(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    half=cv2.resize(gray,(320,180),interpolation=cv2.INTER_AREA)
    lab=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB),(16,9),interpolation=cv2.INTER_AREA).astype(np.float32)
    lab[...,1:]*=1.5
    if not hasattr(thread,"sift"):
        thread.sift=cv2.SIFT_create(nfeatures=1400,contrastThreshold=.025)
    kp,desc=thread.sift.detectAndCompute(gray,None)
    return half,lab,np.float32([key.pt for key in kp]),desc


def run():
    cv2.setNumThreads(1)
    COLOR.mkdir(exist_ok=True)
    ids=json.loads((OUT/"capture.json").read_text())["geometry_ids"]
    source_ids,styles=anchors()
    assets={}
    for i in source_ids:
        with Image.open(photo(i)) as im: assets[i]=fields(np.asarray(im.convert("RGB")))
    descriptors=np.stack([assets[i][1] for i in source_ids])
    look=np.array(source_ids)
    def make(i):
        if i in source_ids:
            chosen=[i]; out=styles[source_ids.index(i)]; support=1.
        else:
            with Image.open(photo(i)) as im: rgb=np.asarray(im.convert("RGB"))
            gray,lab,kp,desc=fields(rgb)
            if not hasattr(thread,"matchers"):
                thread.matchers={}
                for sid in source_ids:
                    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=32))
                    matcher.add([assets[sid][3]]);matcher.train();thread.matchers[sid]=matcher
                thread.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            appearance=np.mean((descriptors-lab)**2,axis=(1,2,3))
            order=list(dict.fromkeys([*np.argsort(appearance)[:6],*np.argsort(abs(look-i))[:4]]))
            al=[]
            for slot in order:
                sid=source_ids[slot];target=assets[sid]
                matches=[a for a,b in thread.matchers[sid].knnMatch(desc,k=2) if a.distance<.76*b.distance]
                if len(matches)<9: continue
                a=np.float32([kp[m.queryIdx] for m in matches]); b=np.float32([target[2][m.trainIdx] for m in matches])
                h,mask=cv2.findHomography(a,b,cv2.RANSAC,3.0,maxIters=600)
                if h is None or mask.sum()<8: continue
                grid=cv2.perspectiveTransform(GRID*2,h)/2
                onscreen=(grid[:,:,0]>=0)&(grid[:,:,0]<=319)&(grid[:,:,1]>=0)&(grid[:,:,1]<=179)
                coverage=float(onscreen.mean())
                if coverage<.17: continue
                # Discount folded or near-singular homographies.
                det=np.diff(grid[:-1],axis=1)[:,:,0]*np.diff(grid[:,:-1],axis=0)[:,:,1]-np.diff(grid[:-1],axis=1)[:,:,1]*np.diff(grid[:,:-1],axis=0)[:,:,0]
                if not .15<float(np.median(det[onscreen[:-1,:-1]]))<5: continue
                score=coverage*np.log1p(float(mask.sum()))/(1+float(appearance[slot])*.0004)
                al.append((score,slot,grid))
            if not al:
                slot=int(np.argmin(appearance))
                al=[(1.,slot,GRID.copy())]
            al.sort(key=lambda x:-x[0]); al=al[:3]
            weights=[]; warped_images=[]; chosen=[]
            for rank,(score,slot,grid) in enumerate(al):
                sid=source_ids[slot]; donor=assets[sid][0]
                warped=cv2.remap(donor,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                residual=np.clip(thread.flow.calc(gray,warped,None),-14,14)
                residual=cv2.GaussianBlur(residual,(5,5),.9)
                xy=cv2.remap(grid,GRID+residual,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                corrected=cv2.remap(donor,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                error=cv2.GaussianBlur(cv2.absdiff(gray,corrected),(9,9),2).astype(np.float32)
                x,y=xy[:,:,0],xy[:,:,1]
                edge=np.minimum.reduce([x,319-x,y,179-y])
                w=np.clip(edge/4,0,1)*np.exp(-error/18)*(score/al[0][0])**2
                # Stronger dominance limits ghosting between independently
                # generated block textures around the same real landmark.
                weights.append(cv2.resize(w**4,(640,360)))
                full=FULL+2*cv2.resize(xy-GRID,(640,360))
                warped_images.append(cv2.remap(styles[slot],full,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101))
                chosen.append(sid)
            weights=np.stack(weights)
            total=weights.sum(0)
            visible=total>1e-5
            out=(np.stack(warped_images)*weights[:,:,:,None]).sum(0)/np.maximum(total[:,:,None],1e-6)
            out=np.rint(out).clip(0,255).astype(np.uint8)
            out[~visible]=warped_images[0][~visible]
            support=float(visible.mean())
        path=COLOR/f"{i:05}.png"
        assert cv2.imwrite(str(path),cv2.cvtColor(out,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,2])
        return dict(source_frame=i,style_anchors=chosen,estimated_overlap_fraction=round(support,5))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=[]
        for row in pool.map(make,ids):
            results.append(row)
            if len(results)%100==0: print("Converted geometry views",len(results),"/",len(ids),flush=True)
    assert len(results)==len(ids)
    dump(COLOR/"records.json",results)


if __name__=="__main__": run()
