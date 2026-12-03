"""Propose room hole geometry from dense optical correspondences in real input photos."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from scipy.ndimage import minimum_filter, uniform_filter
from perception.reconstruction.benchmark import camera_points, render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_dense_loop import arrays
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import TEST, accuracy, name
from scripts.observed_surface_bench import project


def compute(poses,k,photos,source_depth):
    cv2.setNumThreads(3)
    shape=photos[0].shape[:2]
    h,w=shape
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in photos]
    def texture(im):
        f=im.astype(np.float32)
        return np.sqrt(np.maximum(0,uniform_filter(f*f,7)-uniform_filter(f,7)**2))
    tex=list(map(texture,gray))
    flow={}
    for j in range(len(photos)):
        for i in range(j):
            dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            dis.setFinestScale(0)
            flow[i,j]=dis.calc(gray[i],gray[j],None)
            flow[j,i]=dis.calc(gray[j],gray[i],None)
    results={'two_pairs':[],'one_original_anchor':[]}
    for i,cam in enumerate(poses):
        z0=source_depth[i]
        finite=np.isfinite(z0)
        low,high=np.quantile(z0[finite],[.03,.97])*[.8,1.2]
        ys,xs=np.where(~finite&(tex[i]>=3))
        x=np.stack((xs,ys),-1).astype('f4')
        pix=np.c_[x,np.ones(len(x),dtype='f4')].astype('f8')
        rays=(pix@np.linalg.inv(k).T)@cam[:3,:3].T
        samples=np.full((len(photos),len(x)),np.nan)
        anchored=np.zeros(samples.shape,bool)
        for j,other in enumerate(poses):
            if i==j:continue
            moved=x+flow[i,j][ys,xs]
            cell=np.rint(moved).astype(int)
            inframe=(cell[:,0]>=1)&(cell[:,0]<w-1)&(cell[:,1]>=1)&(cell[:,1]<h-1)
            ix=np.flatnonzero(inframe)
            uv=moved[ix]
            u,v=cell[ix].T
            # remap supports fewer than 32767 coordinates per dimension.
            rev=np.empty((len(ix),2),'f4')
            for start in range(0,len(ix),16000):
                part=uv[start:start+16000]
                rev[start:start+len(part)]=cv2.remap(flow[j,i],part[:,None,:],None,cv2.INTER_LINEAR).reshape(-1,2)
            err=np.linalg.norm(uv+rev-x[ix],axis=1)
            photos_delta=abs(photos[i][ys[ix],xs[ix]].astype(float)-photos[j][v,u]).mean(1)
            check=(err<=1.) & (photos_delta<=25) & (tex[j][v,u]>=3)
            ix=ix[check];uv=uv[check];u=u[check];v=v[check]
            ar=rays[ix]
            br=(np.c_[uv,np.ones(len(uv))]@np.linalg.inv(k).T)@other[:3,:3].T
            baseline=other[:3,3]-cam[:3,3]
            cross=np.cross(ar,br)
            scale=(cross*cross).sum(1)
            sine=np.sqrt(scale)/(np.linalg.norm(ar,axis=1)*np.linalg.norm(br,axis=1))
            with np.errstate(divide='ignore',invalid='ignore'):
                depth=(np.cross(baseline,br)*cross).sum(1)/scale
            stable=(sine>=.018)&np.isfinite(depth)&(depth>=low)&(depth<=high)
            xyz=cam[:3,3]+ar[stable]*depth[stable,None]
            b=(xyz-other[:3,3])@other[:3,:3]
            bp=b@k.T
            u_proj=bp[:,:2]/bp[:,2:]
            reproj=(np.linalg.norm(u_proj-uv[stable],axis=1)<=.95)&(b[:,2]>0)
            idx=np.flatnonzero(stable)[reproj]
            ti=ix[idx]
            observed=source_depth[j][v[idx],u[idx]]
            z=b[reproj,2]
            agrees=np.isfinite(observed)&(abs(z-observed)<=.035*z)
            allowed=(~np.isfinite(observed))|agrees
            samples[j,ti[allowed]]=depth[idx][allowed]
            anchored[j,ti]=agrees

        # Find the largest cluster of estimates from independently matched neighbors.
        pair=np.abs(samples[:,None,:]-samples[None,:,:]) <= .04*samples[:,None,:]
        support=pair.sum(0)
        best=np.argmax(support,axis=0)
        ix=np.arange(len(x))
        counts=support[best,ix]
        total=np.where(pair[:,best,ix],samples,0).sum(0)
        both=counts>=2
        any_anchor=anchored.any(0)
        for opt,use in [('two_pairs',both),('one_original_anchor',~both&any_anchor)]:
            if opt=='two_pairs':
                zs=total[use]/counts[use]
            else:
                j=anchored[:,use].argmax(0)
                zs=samples[j,np.flatnonzero(use)]
            p=cam[:3,3]+rays[use]*zs[:,None]
            out_rgb=photos[i][ys[use],xs[use]]
            veto=np.zeros(len(p),bool)
            for j,other in enumerate(poses):
                if j==i:continue
                ids,uv,zz=project(p,other,k,shape)
                base=source_depth[j][uv[:,1],uv[:,0]]
                veto[ids]|=np.isfinite(base)&(zz<.95*base)
            results[opt].append((p[~veto],out_rgb[~veto]))
    return {key:tuple(np.concatenate(v) for v in zip(*rows)) for key,rows in results.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('room','run','learned','mesh','out'):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    xyz,col,poses,k,names,rgb=room_scene(args.room,args.run)
    if len(names)!=5 or set(names)&set(map(name,TEST)):
        raise ValueError('Need five independent inputs')
    mask=[minimum_filter(render_depth(xyz,p,k,im.shape[:2]),3,mode='constant',cval=np.inf)
          for p,im in zip(poses,rgb)]
    proposals=compute(poses,k,rgb,mask)
    for label,(p,c) in proposals.items():
        np.savez_compressed(args.out/(label+'.npz'),points=p,colors=c)
        print(label,len(p),flush=True)
    with np.load(args.learned) as f: prior=f['points']
    with np.load(args.mesh) as f: mesh,_=sample_mesh(f['points'],f['colors'],f['triangles'])
    # Evaluation only from this point forward.
    (s,r,t),held=arrays(pycolmap.Reconstruction(args.room/'raw'),args.room/'raw',poses,names,k)
    cloud=np.r_[xyz,prior,mesh]
    stats={key:[] for key in proposals}
    for pose,im,sparse in held:
        def render(p):
            d=render_depth(p@r.T*s+t,pose,k,im.shape[:2])
            return minimum_filter(d,3,mode='constant',cval=np.inf)
        hole=~np.isfinite(render(cloud))
        for key,(p,c) in proposals.items():
            d=render(p)
            visible,agree=accuracy(d,sparse)
            new=hole&np.isfinite(d)
            stats[key].append(dict(added=int(new.sum()),agree=int((new&agree).sum()),
                                   disagree=int((new&visible&~agree).sum())))
    report={key:dict(points=len(proposals[key][0]),**{k:sum(x[k] for x in v) for k in v[0]},by_camera=v)
            for key,v in stats.items()}
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
