"""Audit competing optional envelope styles on holes only, without updating trusted geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import fit_similarity,render_depth
from scripts.fill_curved_object_gaps import read_reference
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.observed_surface_bench import paint,splat_rgb


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();d=a.room;g=d/'generation';x=d/'learned-depth-check'
    tests=['DSCF4668.JPG','DSCF4671.JPG','DSCF4674.JPG']
    with np.load(x/'sweep-fifth-4675-rgb/geometry.npz') as f:
        names,poses,K,p0=(f[q] for q in ('image_names','poses','intrinsics','points'));p0=np.r_[p0,f['fill']]
    ref=read_reference(d/'raw',set(tests)|set(names))
    s,r,t,_=fit_similarity(poses[:,:3,3],np.stack([ref[n][0][:3,3] for n in names]))
    def world(pts):return pts@r.T*s+t
    for path in ('sweep-fifth-4675-learned/s12-t40-v2-a0.npz','fifth-4675-dense-rgb-matches/two_pairs.npz'):
        with np.load(x/path) as f:p0=np.r_[p0,f['points']]
    with np.load(g/'chair-source-depth/combined-viewer-layer.npz') as f:p0=np.r_[p0,f['points']]
    p0=world(p0)
    by_name={}
    for n in tests:
        cam=ref[n][0]
        image=np.array(Image.open(d/'raw'/n).convert('RGB'))
        shape=image.shape[:2]
        z=minimum_filter(render_depth(p0,cam,K,shape),3,mode='constant',cval=np.inf)
        by_name[n]=cam,image,~np.isfinite(z)
    files={
        'padded':'room-envelope/inferred-room-envelope.npz',
        'tight':'room-envelope-tight/inferred-room-envelope.npz',
        'hallucinated_texture':'room-envelope-image-tests/textured-envelope.npz',
        'furniture_proxy':'room-envelope-furniture/envelope-with-furniture-backs.npz'}
    res={}
    for case,path in files.items():
        with np.load(g/path) as f:
            pos,col=sample_mesh(f['points'],f['colors'],f['triangles'])
        pos=world(pos); rows={}
        for n,(cam,real,holes) in by_name.items():
            rgb,z=paint(pos,col,cam,K,real.shape[:2]);img=splat_rgb(rgb,z)
            filled=holes&np.isfinite(minimum_filter(z,3,mode='constant',cval=np.inf))
            rows[n]=dict(gap_pixels=int(holes.sum()),covered=int(filled.sum()),
                    optional_rgb_mae=float(abs(img[filled].astype(float)-real[filled]).mean()))
        res[case]=rows
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'appearance-audit.json').write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps(res,indent=2))


if __name__=='__main__':main()
