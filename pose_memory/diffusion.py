"""Camera-indexed WorldMem sampling with optional latent guidance."""
from contextlib import nullcontext
import hashlib
import json

import numpy as np
import torch

from denoise import condition
from worldmem_video_bank import install_video_retrieval


def write_json(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(path)


def save(path,**arrays):
    temp=path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    temp.replace(path)


def sha(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def key(pose):
    nums=np.rint(pose.astype(np.float64)*10000).astype(np.int64)
    nums[3:]%=3600000
    return "_".join(map(str,nums))


def wrap(x):
    return (x+180)%360-180


def nearest(bank,pose,anchors=False):
    poses=bank[2][:,0]
    ids=np.arange(len(poses))
    if anchors:
        # Use original converted keyframes as local roots. The remaining
        # recorded frames are eligible for the eight standard FOV slots.
        ids=np.unique(np.r_[np.arange(0,len(poses),15),len(poses)-1])
    dist=np.linalg.norm(poses[ids,:3]-pose[:3],axis=1)
    angle=np.linalg.norm(wrap(poses[ids,3:]-pose[3:]),axis=1)
    # Broader search for an independently predicted anchor. A raw recording
    # can condition the final view strongly only inside the original tight gate.
    cost=(dist/(2.0 if anchors else .5))**2+(angle/8.)**2
    index=len(ids)-1-int(np.argmin(cost[::-1]))
    return int(ids[index]),float(dist[index]),float(angle[index]),float(cost[index])


def context(bank,root):
    local=np.maximum(0,root-np.array([6,3,0]))
    ids=np.r_[np.setdiff1d(np.arange(len(bank[0])),local),local]
    state=[np.ascontiguousarray(x[ids]) for x in bank]
    state[4][-3:,0]=bank[4][-1,0]+np.arange(1,4)
    return state,ids


def direction(source,pose):
    # A pose has a fixed incoming direction from its recorded anchor. Reversing
    # the rollout does not change the action used to create this cache entry.
    dx,_,dz=pose[:3]-source[:3]
    theta=np.deg2rad(source[4])
    forward=dx*np.sin(theta)+dz*np.cos(theta)
    left=dx*np.cos(theta)-dz*np.sin(theta)
    control=np.zeros(25,np.float32)
    if abs(forward)>.09:
        control[11 if forward>0 else 12]=1
    if abs(left)>.09:
        control[13 if left>0 else 14]=1
    control[15:17]=np.clip(wrap(pose[3:]-source[3:])/15,-1,1)*[1,-1]
    return control


def sample(model,device,state,pose,control,n_recorded,seed,prior=None):
    """One native WorldMem step with the exact fractional camera supplied."""
    from algorithms.worldmem.df_video import euler_to_camera_to_world_matrix

    history=[]
    install_video_retrieval(model,n_recorded,history)
    n=len(state[0])
    z=torch.from_numpy(state[0])
    actions=torch.from_numpy(np.concatenate((state[1],control[None,None]))).to(device)
    poses=torch.from_numpy(np.concatenate((state[2],pose[None,None]))).to(device)
    c2w=euler_to_camera_to_world_matrix(poses[-1:]).cpu().numpy()
    matrices=torch.from_numpy(np.concatenate((state[3],c2w))).to(device)
    tick=state[4][-1:]+1
    ticks=torch.from_numpy(np.concatenate((state[4],tick))).to(device)
    receipt={}
    guidance=nullcontext()
    if prior is not None:
        latent,weight=prior
        target=torch.from_numpy(latent).to(device)
        guidance=condition(model.diffusion_model,"inverted",target,
                           torch.ones((1,1,18,32),device=device),weight,receipt)
    with torch.random.fork_rng(devices=[device]),guidance:
        torch.manual_seed(seed)
        noise=torch.randn((1,*z.shape[1:])).clamp(-model.clip_noise,model.clip_noise)
        refs=model._generate_condition_indices(n,8,z,poses,ticks,1)
        assert refs.shape==(8,1) and len(set(refs[:,0]))==8 and np.all((refs>=0)&(refs<n-3))
        x=torch.cat([z[-3:],noise,z[refs[:,0]]]).to(device)
        actions_in,rays,offsets=model._prepare_conditions(n-3,n,1,actions,poses,matrices,ticks,
                                                           refs,image_width=640,image_height=360)
        schedule=model._generate_scheduling_matrix(1)
        assert len(schedule)-1==20
        for i in range(20):
            a,b=model._prepare_noise_levels(schedule,i,n,1,8)
            x=model.diffusion_model.sample_step(x,actions_in,rays,a[n-3:],b[n-3:],current_frame=n,
                mode="validation",reference_length=8,frame_idx=offsets)
        output=x[3:4].contiguous()
        rgb=model.decode(output).cpu().numpy()[0,0].transpose(1,2,0)
        assert np.isfinite(rgb).all() and rgb.std()>.01
        rgb=np.rint(rgb.clip(0,1)*255).astype(np.uint8)
    assert bool(receipt)==(prior is not None)
    tail=(output.cpu().numpy(),control[None,None],pose[None,None],c2w,tick)
    return rgb,tail,refs[:,0],receipt
