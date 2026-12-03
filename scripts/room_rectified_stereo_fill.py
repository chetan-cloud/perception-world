"""Measure rectified stereo as a second input-only depth cue for room gaps."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_dense_loop import arrays
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import TEST, accuracy, name
from scripts.observed_surface_bench import project


def disparity(gray, k, cam0, cam1, anchors):
    h,w=gray[0].shape
    size=(w,h)
    R=cam1[:3,:3].T@cam0[:3,:3]
    t=cam1[:3,:3].T@(cam0[:3,3]-cam1[:3,3])
    r0,r1,p0,p1,q,_,_=cv2.stereoRectify(k,None,k,None,size,R,t.reshape(3,1),flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    vert=abs(p1[1,3])>abs(p1[0,3])
    axis=int(vert)
    # If the rectification warps an image too strongly, skip this pair.
    if not np.isfinite(q).all() or abs(q[3,2])<1e-8:return None
    warped=[]; support=[]
    for im,r,p in zip(gray,[r0,r1],[p0,p1]):
        m0,m1=cv2.initUndistortRectifyMap(k,None,r,p,size,cv2.CV_32FC1)
        out=cv2.remap(im,m0,m1,cv2.INTER_LINEAR)
        good=(m0>=2)&(m0<w-2)&(m1>=2)&(m1<h-2)
        warped.append(np.ascontiguousarray(out.T if vert else out))
        support.append(good.T if vert else good)
    rectified=(anchors-cam0[:3,3])@cam0[:3,:3]@r0.T
    depth=rectified[:,2]
    valid=np.isfinite(depth)&(depth>0)
    if valid.sum()<64:return None
    ds=-p1[axis,3]/depth[valid]
    lo,hi=np.quantile(ds,[.04,.96])
    minimum=int(np.floor(lo))-8
    maximum=int(np.ceil(hi))+8
    nd=int(np.ceil((maximum-minimum)/16))*16
    if nd<16 or nd>224 or abs(minimum)+nd>warped[0].shape[1]*.7:return None
    def solve(aa,bb,ll):
        s=cv2.StereoSGBM_create(minDisparity=ll,numDisparities=nd,blockSize=5,
                P1=180,P2=900,disp12MaxDiff=1,uniquenessRatio=13,
                speckleWindowSize=44,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return s.compute(aa,bb).astype('f4')/16
    d=solve(*warped,minimum)
    rl=-(minimum+nd-1)
    rev=solve(*warped[::-1],rl)
    y,x=np.nonzero((d>=minimum)&support[0])
    offset=d[y,x]
    x2=np.rint(x-offset).astype(int)
    good=(x2>=0)&(x2<d.shape[1])
    y,x,x2,offset=[a[good] for a in (y,x,x2,offset)]
    back=rev[y,x2]
    good=(back>=rl)&(np.abs(back+offset)<1.3)&support[1][y,x2]
    y,x,offset=y[good],x[good],offset[good]
    u,v=(y,x) if vert else (x,y)
    hs=np.c_[u,v,offset,np.ones(len(offset))]@q.T
    ii=np.flatnonzero(np.abs(hs[:,3])>1.e-9)
    pr=hs[ii,:3]/hs[ii,3:]
    kept=(pr[:,2]>0)&np.isfinite(pr).all(1)
    world=pr[kept]@r0@cam0[:3,:3].T+cam0[:3,3]
    return world


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('room','run','fill','mesh','rgb_matches','out'):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(3)
    pts,col,poses,k,names,photos=room_scene(a.room,a.run)
    if len(photos)!=5 or set(names)&set(map(name,TEST)):raise ValueError('Need independent inputs')
    shape=photos[0].shape[:2]
    grays=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in photos]
    source_depth=[minimum_filter(render_depth(pts,c,k,shape),3,mode='constant',cval=np.inf) for c in poses]
    near=range(len(poses))
    proposals=[[] for _ in poses]
    pair_n=[]
    anchors=pts[::12]
    for i in near:
        for j in range(i+1,len(poses)):
            p=disparity((grays[i],grays[j]),k,poses[i],poses[j],anchors)
            if p is None:continue
            pair_n.append((i,j,len(p)))
            # Accumulate one nearest-depth map per independent stereo pair and source view.
            for k0 in (i,j):
                d=render_depth(p,poses[k0],k,shape)
                proposals[k0].append(d)
    new={}
    for choice in ('two_stereo_pairs','one_pair_original_anchor'):
        xyz=[];cols=[]
        for i,group in enumerate(proposals):
            if not group:continue
            z0=source_depth[i]
            depths=np.stack(group,axis=0)
            with np.errstate(invalid='ignore'):
                agree=np.isfinite(depths[:,None,:,:]) & (abs(depths[:,None,:,:]-depths[None,:,:,:])<=.035*depths[:,None,:,:])
            counts=agree.sum(0)
            best=counts.argmax(0)
            y,x=np.where(~np.isfinite(z0)&(counts.max(0)>=(2 if choice=='two_stereo_pairs' else 1)))
            vals=depths[best[y,x],y,x]
            pixels=np.c_[x,y,np.ones(len(x))]@np.linalg.inv(k).T
            world=(pixels*vals[:,None])@poses[i,:3,:3].T+poses[i,:3,3]
            colors=photos[i][y,x]
            support=np.zeros(len(x),int); conflicts=np.zeros(len(x),bool)
            appearance=np.zeros(len(x),int)
            for j,c in enumerate(poses):
                if i==j:continue
                a0,uv,z=project(world,c,k,shape);u,v=uv.T
                zd=source_depth[j][v,u]
                looks=(abs(colors[a0].astype(float)-photos[j][v,u]).mean(1)<=28)
                appearance[a0]+=looks
                support[a0]+=looks&np.isfinite(zd)&(abs(zd-z)<=.035*z)
                conflicts[a0]|=np.isfinite(zd)&(z<.95*zd)
            good=~conflicts & (appearance>0)
            if choice=='one_pair_original_anchor':good&=(support>0)&(counts.max(0)[y,x]<2)
            xyz.append(world[good]);cols.append(colors[good])
        new[choice]=(np.concatenate(xyz),np.concatenate(cols))
        np.savez_compressed(a.out/(choice+'.npz'),points=new[choice][0],colors=new[choice][1])
    with np.load(a.fill) as f: prior=f['points']
    with np.load(a.mesh) as f: mesh,_=sample_mesh(f['points'],f['colors'],f['triangles'])
    with np.load(a.rgb_matches) as f: previous=f['points']
    # Evaluation data is opened only after both stereo proposals are fixed.
    (s,r,t),held=arrays(pycolmap.Reconstruction(a.room/'raw'),a.room/'raw',poses,names,k)
    cloud=np.r_[pts,prior,mesh,previous]
    rows={k:[] for k in new}
    for pose,im,ref in held:
        def z(p):
            d=render_depth(p@r.T*s+t,pose,k,shape)
            return minimum_filter(d,3,mode='constant',cval=np.inf)
        hole=~np.isfinite(z(cloud))
        for lab,(pc,_) in new.items():
            d=z(pc); vis,ag=accuracy(d,ref)
            add=hole & np.isfinite(d)
            rows[lab].append(dict(added=int(add.sum()),correct=int((add&ag).sum()),
                                  incorrect=int((add&vis&~ag).sum())))
    report=dict(pair_candidates=pair_n, variants={
        k:dict(points=len(new[k][0]),**{x:sum(v[x] for v in vals) for x in vals[0]},per_view=vals)
        for k,vals in rows.items()})
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
