"""Color conversion and adjacent-frame rotation for a turning camera."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation


def phone_rgb(rgb):
    """Convert the source HLG/BT.2020 samples to SDR sRGB as for the 5 Hz inputs."""
    signal = np.arange(256, dtype=np.float32) / 255
    a = .17883277
    linear = np.where(signal <= .5, signal**2/3,
                      (np.exp((signal-.55991073)/a)+.28466892)/12)
    matrix = np.array([[1.66049,-.58764,-.07285],[-.12455,1.1329,-.00835],
                       [-.01815,-.10058,1.11873]],np.float32)
    scene = linear[rgb] @ matrix.T
    luma = np.maximum(scene @ np.array([.2126,.7152,.0722],np.float32), 1e-8)
    bright = 4.93*luma**1.2
    mapped = bright*(1+bright/(4.93**2))/(1+bright)
    color = np.maximum(scene, 0)*(mapped/luma)[...,None]
    srgb = np.where(color<=.0031308, 12.92*color, 1.055*color**(1/2.4)-.055)
    return np.rint(np.clip(srgb,0,1)*255).astype(np.uint8)


def rotation_step(a,b,inv_k):
    p = cv2.goodFeaturesToTrack(a,420,.009,5,blockSize=5)
    opts=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,18,.02))
    q,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    back,ok2,_ = cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    valid=(ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm((back-p)[:,0],axis=1)<1.25)
    p=p[valid,0]; q=q[valid,0]
    if len(p)<12:
        raise ValueError('Too few visible corners to estimate the camera rotation')
    h,inliers=cv2.findHomography(p,q,cv2.RANSAC,1.8)
    if h is None or inliers.sum()<10:
        raise ValueError('Too few matches for a camera rotation')
    def rays(pixels):
        ray=np.column_stack([pixels,np.ones(len(pixels))]) @ inv_k.T
        return ray/np.linalg.norm(ray,axis=1)[:,None]
    keep=inliers[:,0]>0
    rot,_=Rotation.align_vectors(rays(q[keep]),rays(p[keep]))
    return rot.as_matrix().T,int(keep.sum())
