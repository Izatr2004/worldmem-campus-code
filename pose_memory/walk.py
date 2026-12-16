"""First predict independent camera views, then sample an action-conditioned walk."""
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image

import diffusion as wm
from guidance import prior, stabilize

TAIL=("z","action","pose","camera_to_world","tick")


def local_root(bank,p):
    k,_,_,_=wm.nearest(bank,p,anchors=True)
    # Ensure three distinct contexts even at the start of a recording.
    return max(6,k)


def audit(bank,p):
    roots=np.array([local_root(bank,q) for q in p])
    for k in np.unique(roots):
        ids=k-np.array([6,3,0])
        assert ids.min()>=0 and ids.max()<len(bank[0])
    meta=[wm.nearest(bank,q) for q in p]
    print("Bank",len(bank[0]),"forecast roots",len(np.unique(roots)),
          "record gate",sum(m[-1]<1 for m in meta),"home",meta[0],flush=True)


def predict(folder,data):
    p,_,signature,bank,model,device=data
    store=folder/"predictions"
    store.mkdir(exist_ok=True,parents=True)
    seen=None
    # The final check uses the same entry as the first requested camera.
    jobs=np.arange(len(p)-1)
    for order,t in enumerate(jobs,1):
        pose=p[t]
        label=wm.key(pose)
        dest=store/(label+".npz")
        if dest.exists():
            with np.load(dest,allow_pickle=False) as d:
                assert str(d["signature"])==signature and wm.key(d["pose"])==label
            continue
        k=local_root(bank,pose)
        if seen!=k:
            state,ids=wm.context(bank,k)
            seen=k
        action=wm.direction(bank[2][k,0],pose)
        rgb,tail,refs,receipt=wm.sample(model,device,state,pose,action,len(ids),42517)
        assert not receipt and len(ids)==len(bank[0])
        wm.save(dest,signature=signature,seed=42517,pose=pose,root=k,action=action,latent=tail[0][0],
                local=ids[-3:],references=ids[refs],guide=False,sha=wm.sha(tail[0][0]))
        print(f"{order}/{len(jobs)} camera {t} recording {k}",flush=True)


def sequence(folder,data):
    p,controls,signature,bank,model,device=data
    ck=folder/"checkpoints"
    ck.mkdir(exist_ok=True,parents=True)
    zs=[]
    for q in p[:-1]:
        with np.load(folder/"predictions"/(wm.key(q)+".npz"),allow_pickle=False) as item:
            assert str(item["signature"])==signature and wm.key(q)==wm.key(item["pose"])
            assert str(item["sha"])==wm.sha(item["latent"])
            assert not item["guide"] and int(item["seed"])==42517
            zs.append(item["latent"])
    zall=np.stack(zs)
    forecast_signature=signature
    signature=hashlib.sha256(signature.encode()+Path(__file__).read_bytes()).hexdigest()
    main=(p[:-1],zall)
    first=local_root(bank,p[0])
    state,ids=wm.context(bank,first)
    m=len(ids)
    seen={}
    prev=None
    start=time.monotonic()
    for t,(q,control) in enumerate(zip(p,controls)):
        z,weight,meta=prior(bank,main,q,"bridge")
        meta.update(carry=0.,return_to=-1)
        # Away from recorded poses, let the action-conditioned sample move
        # forward. Preserve the old strength for turning and exact revisits.
        if prev is not None and control[11] and wm.key(q) not in seen:
            r=float(meta["record_gate"])
            speed=float(np.linalg.norm(q[:3]-prev[0][:3]))
            rot=abs(float(control[16]))*15.
            release=min(1.,speed/.19)*np.exp(-.5*(rot/6.)**2)
            weight=float(weight)-.11*(1-r)*float(release)
        fresh=z
        z,weight,meta=stabilize(q,prev,z,weight,meta,seen)
        if control[11] and meta["carry"]>.18:
            meta["carry"]=.18
            z=.82*fresh+.18*prev[1]
        seed=70300+t
        key=wm.key(q)
        assert 0<weight<=.975001 and z.dtype==np.float32
        f=ck/f"{t:03d}.npz"
        png=folder/f"{t:03d}.png"
        if f.exists() and png.exists():
            with np.load(f,allow_pickle=False) as d:
                assert str(d["signature"])==signature and str(d["prior_sha"])==wm.sha(z)
                assert float(d["weight"])==weight and int(d["seed"])==seed
                tail=[d[k] for k in TAIL]
        else:
            rgb,tail,refs,receipt=wm.sample(model,device,state,q,control,m,seed,(z,weight))
            assert receipt["levels"]==[6,5,4,3,2,1]
            Image.fromarray(rgb).save(png,compress_level=1)
            wm.save(f,**dict(zip(TAIL,tail)),**meta,**receipt,refs=refs,key=key,weight=weight,
                    seed=seed,signature=signature,rgb_hash=wm.sha(rgb),prior_sha=wm.sha(z))
        prev=q,tail[0][0]
        seen.setdefault(key,(t,prev[1]))
        state=[np.concatenate([old,new]) for old,new in zip(state,tail)]
        print(f"{t+1}/{len(p)} {time.monotonic()-start:.1f}s  record {meta['record_gate']:.3f}  visited {meta['return_to']}",flush=True)
    wm.write_json(folder/"complete.json",dict(signature=signature,forecast_signature=forecast_signature,
        first=first,frames=len(p),observed=m,forecasts=len(zs)))
