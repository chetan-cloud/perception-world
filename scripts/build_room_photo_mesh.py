"""Build the standalone five-photo room viewer with projective photo textures."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("run","mesh","fill","objects","still","output"):
        ap.add_argument(k,type=Path)
    ap.add_argument("--extra",type=Path,help="Optional paired-photo correspondences")
    ap.add_argument("--inferred",type=Path,help="Optional generated-appearance points in this run coordinate system")
    args=ap.parse_args()
    with np.load(args.run/'geometry.npz') as g:
        poses,k,names=g['poses'],g['intrinsics'],g['image_names']
        p=np.concatenate([g['points'],g['fill']]); c=np.concatenate([g['colors'],g['fill_colors']])
    assert len(names)==5
    old_count=len(p)
    with np.load(args.fill) as g:
        wide_count=len(g['points'])
        p=np.concatenate([p,g['points']]);c=np.concatenate([c,g['colors']])
    extra_count=0
    if args.extra:
        with np.load(args.extra) as g:
            extra_count=len(g['points'])
            p=np.concatenate([p,g['points']]);c=np.concatenate([c,g['colors']])
    inferred_count=0
    if args.inferred:
        with np.load(args.inferred) as g:
            inferred_count=len(g['points'])
            p=np.concatenate([p,g['points']]);c=np.concatenate([c,g['colors']])
    with np.load(args.mesh) as g:
        mp,mc,source,faces,owners=[g[key] for key in ('points','colors','source','triangles','owner')]
        faces=faces.copy()
    camera=poses[2]
    def local(v):
        x=(v-camera[:3,3])@camera[:3,:3]
        x[...,1]*=-1
        return x
    nodes=local(mp)
    a,b,d=nodes[faces].transpose(1,0,2)
    back=(np.cross(b-a,d-a)*(a-local(poses[:,:3,3])[source])).sum(1)>0
    faces[back]=faces[back][:,[0,2,1]]
    owner=owners[faces[:,0]]
    order=np.lexsort((source,owner))
    faces,source,owner=faces[order],source[order],owner[order]
    xyz=local(p)
    lo=np.minimum(xyz.min(0),nodes.min(0))
    span=np.maximum(xyz.max(0),nodes.max(0))-lo
    def enc(v):return base64.b64encode(v).decode()
    def quant(v):return enc(np.rint((v-lo)/span*65535).astype('<u2').tobytes())
    uvq=np.zeros((*faces.shape,3),dtype='<f4')
    groups=[]
    photos=[]
    for cam_i,name in enumerate(names):
        fp=args.run/'input_rgb'/str(name)
        with Image.open(fp) as f: width,height=f.size
        photos.append('data:image/jpeg;base64,'+enc(fp.read_bytes()))
        use=source==cam_i
        v=mp[faces[use]]
        q=(v-poses[cam_i,:3,3])@poses[cam_i,:3,:3]@k.T
        uvq[use]=np.stack(((q[...,0]+.5*q[...,2])/width,(q[...,1]+.5*q[...,2])/height,q[...,2]),axis=-1)
    boundary=np.r_[0,np.flatnonzero((source[1:]!=source[:-1])|(owner[1:]!=owner[:-1]))+1,len(faces)]
    for start,end in zip(boundary[:-1],boundary[1:]):
        groups.append(dict(id=int(owner[start]),source=int(source[start]),offset=int(start*3),count=int((end-start)*3)))
    objects=json.loads(args.objects.read_text())['mesh_instances']
    meta=dict(min=lo.tolist(),span=span.tolist(),pivot=float(np.median(xyz[:100000,2])),
              fovscale=float(2*k[1,1]/height),imageAspect=width/height,points=old_count,wide=wide_count,
              objects=objects,groups=groups,extra=extra_count,inferred=inferred_count)
    import io
    img=Image.open(args.still).convert('RGB'); b=io.BytesIO(); img.save(b,format='JPEG',quality=87)
    s=(Path(__file__).parent/'room_viewer/photo_mesh.template.html').read_text()
    for key,value in dict(META=json.dumps(meta),POSITIONS=quant(xyz),COLORS=enc(c.astype('u1').tobytes()),
                          MESH_POS=quant(nodes[faces]),MESH_RGB=enc(mc[faces].astype('u1').tobytes()),
                          MESH_UV=enc(uvq.tobytes()),PHOTOS=json.dumps(photos),
                          STILL='data:image/jpeg;base64,'+enc(b.getvalue())).items():
        s=s.replace('__'+key+'__',value)
    args.output.write_text(s)


if __name__=='__main__':
    main()
