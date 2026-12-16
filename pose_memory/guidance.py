"""Build a prior from the observed, predicted and previously visited cameras."""
import numpy as np

import diffusion as wm


def weighted(z,w):
    # All inputs to the average use the same latent coordinate system.
    # A small variance correction helps avoid washed-out VAE features.
    select=np.flatnonzero(w>np.max(w)*.01)
    coef=w[select].astype(np.float32)
    coef/=coef.sum()
    layers=z[select]
    mean=np.tensordot(coef,layers,axes=(0,0))
    rms=np.sqrt(np.dot(coef,np.mean(layers**2,axis=(1,2,3,4))))
    factor=min(1.09,float(rms/np.sqrt(np.mean(mean**2)+1e-8)))
    return mean*factor,select,coef


def prior(bank,cache,p,arm):
    idx,dist,angle,cost=wm.nearest(bank,p)
    u=max(0.,1-cost)
    rw=.95*u*u*(3-2*u)
    meta=dict(record_id=idx,distance=dist,angle=angle,record_gate=rw)
    if cache is None:
        # A full turn in place. The short recording covers every heading.
        assert cost<1
        if arm=="nearest" or cost<1e-10:
            return bank[0][idx],rw,dict(meta,ids=[idx],coefs=[1.])
        # Use one vote per degree of yaw, including wraparound. Uneven
        # source frame density would otherwise over-weight stationary spans.
        cameras=bank[2][:,0]
        err=wm.wrap(cameras[:,3:]-p[3:])
        yawbin=np.rint(cameras[:,4]).astype(int)%360
        density=np.bincount(yawbin,minlength=360)[yawbin]
        weights=np.exp(-.5*((err[:,1]/1.8)**2+(err[:,0]/4)**2))/density
        z,ids,w=weighted(bank[0],weights)
        return z,.65+.22*rw,dict(meta,ids=ids,coefs=w)
    if wm.key(bank[2][idx,0])==wm.key(p):
        return bank[0][idx],.95,dict(meta,ids=[],coefs=[])
    poses,zs=cache
    # A continuous function of camera position and wrapped angles, independent
    # of path traversal order. Count each cached coordinate once.
    spatial,angular=(.42,5.2) if arm=="local" else (.48,7.1)
    ds=((poses[:,:3]-p[:3])/spatial)**2
    da=(wm.wrap(poses[:,3:]-p[3:])/angular)**2
    d2=ds.sum(1)+da.sum(1)
    weights=np.exp(-.5*(d2-d2.min()))
    z,ids,w=weighted(zs,weights)
    fw=(.50 if arm=="local" else .43)*(1-rw)
    target=(rw*bank[0][idx]+fw*z)/(rw+fw)
    return target,rw+fw,dict(meta,ids=ids,coefs=w)


def stabilize(pose,prev,z,weight,meta,seen):
    # Keep the independent forecast cache immutable. The first sample from a
    # completed visit is a second, separate memory for a true return.
    k=wm.key(pose)
    if k in seen and meta["record_gate"]<.94:
        i,target=seen[k]
        return target,.90,dict(meta,return_to=i,carry=0.)
    if prev is None or meta["record_gate"]>=.94:
        return z,weight,meta
    old,view=prev
    # Subdue large changes in the target during small motions. Release the
    # temporal constraint during substantial turns or near a recorded view.
    err=float(np.mean(np.abs(view-z)))
    rot=float(np.linalg.norm(wm.wrap(pose[3:]-old[3:])))
    carry=(.23+.37*np.clip((err-.10)/.31,0.,1.))*np.exp(-.5*(rot/7.)**2)*(1-meta["record_gate"])
    return (1-float(carry))*z+float(carry)*view,weight,dict(meta,carry=float(carry))
