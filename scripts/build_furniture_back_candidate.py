"""Close only the body of upholstered objects, as an optional visibility fallback."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull,QhullError


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('mesh','report','envelope','out'):
        p.add_argument(key,type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    with np.load(a.mesh) as f:
        p0,c0,owner=(f[k] for k in ('points','colors','owner'))
    with np.load(a.envelope) as f:
        xyz,colors,tri=(f[k] for k in ('points','colors','triangles'))
        bounds={key:f[key] for key in f.files if key.startswith('bounds_')}
    all_p=[xyz];all_c=[colors];all_t=[tri]
    metadata=json.loads(a.report.read_text())
    info={}
    for obj in metadata['mesh_instances']:
        # Do not close the open space below a table, hollow bowl, etc.
        label=obj['label']
        if label not in ('chair','couch'):continue
        visible=owner==obj['id']
        q,c=p0[visible],c0[visible]
        if len(q)<450:continue
        center=np.median(q,axis=0)
        lo,hi=np.quantile(q,[.015,.985],axis=0)
        valid=((q>=lo)&(q<=hi)).all(1)
        q,c=q[valid],c[valid]
        density=np.maximum((hi-lo)*.022,1e-6)
        unique=np.unique(np.floor((q-lo)/density).astype(int),axis=0,return_index=True)[1]
        q,c=q[unique],c[unique]
        if len(q)<120:continue
        # Inset the visual proxy so that the point cloud still defines the
        # exact photographed front and silhouette rather than the fallback.
        proxy=center+.92*(q-center)
        try: hull=ConvexHull(proxy,qhull_options='QJ')
        except QhullError:continue
        median=np.median(c,axis=0)
        c=np.rint(.73*median+.27*c).clip(0,255).astype('u1')
        all_t.append(hull.simplices+sum(len(pts) for pts in all_p))
        all_p.append(proxy);all_c.append(c)
        info[str(obj['id'])]=dict(label=label,vertices=len(proxy),triangle_count=len(hull.simplices))
    np.savez_compressed(a.out/'envelope-with-furniture-backs.npz',points=np.concatenate(all_p),
                        colors=np.concatenate(all_c),triangles=np.concatenate(all_t),**bounds)
    (a.out/'report.json').write_text(json.dumps(dict(appearance_only=True,objects=info),indent=2)+'\n')
    print((a.out/'report.json').read_text())


if __name__=='__main__':main()
