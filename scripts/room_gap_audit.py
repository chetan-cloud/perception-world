"""Audit gap-fills on the three reserved living-room cameras; no fitting to their RGB."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_room_bench import TEST, name, camera_pose, accuracy
from scripts.observed_surface_bench import paint, splat_rgb
from scripts.mipnerf_object_mesh import sample_mesh


def metrics(before, added, sparse, shape):
    seen = np.isfinite(before)
    new = ~seen & np.isfinite(added)
    after = np.where(seen,before,added)
    measured, agree = accuracy(after, sparse)
    return dict(pixels=int(np.prod(shape)), base_coverage=int(seen.sum()), new_pixels=int(new.sum()),
                remaining=int((~np.isfinite(after)).sum()), sparse_reference=int(measured.sum()),
                base_agreement=int((agree & seen).sum()), fill_agreement=int((agree & new).sum()),
                fill_disagreement=int((measured & new & ~agree).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for q in ('room','run','candidate','output'):
        p.add_argument(q,type=Path)
    p.add_argument('--mesh',type=Path)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    pts,colors,poses,k,names,_=room_scene(a.room,a.run)
    assert len(names)==5 and not set(names)&set(map(name,TEST))
    with np.load(a.candidate) as f: fill,fill_colors=f['points'],f['colors']
    if a.mesh:
        with np.load(a.mesh) as f:
            mesh,mcol=sample_mesh(f['points'],f['colors'],f['triangles'])
    else:
        mesh,mcol=np.empty((0,3)),np.empty((0,3),dtype=np.uint8)
    ref=pycolmap.Reconstruction(a.room/'raw')
    reference_poses=np.stack([camera_pose(ref.find_image_with_name(str(n))) for n in names])
    s,r,t,_=fit_similarity(poses[:,:3,3],reference_poses[:,:3,3])
    sheet=Image.new('RGB',(1540,1250),(15,22,32))
    draw=ImageDraw.Draw(sheet)
    heading=ImageFont.truetype('DejaVuSans.ttf',32)
    body=ImageFont.truetype('DejaVuSans.ttf',19)
    draw.text((16,12),'Living room · five photos, three real holdouts',font=heading,fill='white')
    for j,title in enumerate(('Withheld photo','Reconstruction + gap fill','Gap map')):
        draw.text((16+510*j,65),title,font=body,fill='white')
    rows={}
    for i,idx in enumerate(TEST):
        nm=name(idx)
        photo=np.array(Image.open(a.room/'raw'/nm).convert('RGB'))
        ob=ref.find_image_with_name(nm)
        cam=camera_pose(ob)
        sparse=np.array([ref.points3D[q.point3D_id].xyz for q in ob.points2D if q.has_point3D()])
        shape=photo.shape[:2]
        def render(p0,c0):
            rgb,z=paint(p0@r.T*s+t,c0,cam,k,shape)
            return splat_rgb(rgb,z),minimum_filter(z,3,mode='constant',cval=np.inf)
        base_rgb,base=render(pts,colors)
        fill_rgb,fill_z=render(fill,fill_colors)
        mesh_rgb,mesh_z=render(mesh,mcol)
        added=np.where(np.isfinite(fill_z),fill_z,mesh_z)
        add_rgb=np.where(np.isfinite(fill_z)[...,None],fill_rgb,mesh_rgb)
        combined=np.where(np.isfinite(base)[...,None],base_rgb,add_rgb)
        holes=~np.isfinite(base)
        new=holes & np.isfinite(added)
        missed=holes & ~new
        gap=(photo*.67).astype('u1')
        gap[new]=(.28*photo[new]+.72*np.array([67,232,196])).astype('u1')
        gap[missed]=(.36*photo[missed]+.64*np.array([255,104,119])).astype('u1')
        truth=render_depth(sparse,cam,k,shape)
        rows[nm]=metrics(base,added,truth,shape)
        rows[nm]['mesh_only_pixels']=int((holes & ~np.isfinite(fill_z) & np.isfinite(mesh_z)).sum())
        for j,panel in enumerate((photo,combined,gap)):
            im=Image.fromarray(panel)
            im.thumbnail((493,329),Image.Resampling.LANCZOS)
            sheet.paste(im,(16+510*j,100+371*i))
        draw.text((16,433+371*i),f'{nm} | filled {new.sum():,} holes; {missed.sum():,} still open',font=body,fill='white')
    draw.text((16,1222),'Teal: newly rendered from inferred geometry. Pink: still empty. Neither means verified depth.',font=body,fill='white')
    ppm = a.output/'render.ppm'
    with ppm.open('wb') as f:
        f.write(f'P6\n{sheet.width} {sheet.height}\n255\n'.encode())
        f.write(sheet.tobytes())
    subprocess.run([sys.executable, '-c',
                    'import sys; from PIL import Image; Image.open(sys.argv[1]).save(sys.argv[2])',
                    str(ppm), str(a.output/'Living room - coverage and remaining gaps.png')], check=True)
    ppm.unlink()
    report=dict(inputs=list(names),total={k:sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))},by_frame=rows)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
