"""Evaluate RGB-only dot-layer priority against held-out TUM sensor depth."""
import argparse
from pathlib import Path
import numpy as np,json
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import fit_similarity,render_depth
from scripts.learned_depth_gap_loop import tum_scene
from scripts.room_dense_gap_matches import compute


def main(root, learned, o):
    o.mkdir(parents=True,exist_ok=True)
    pts,rgb,p,k,names,photos=tum_scene(root)
    path=o/'photo-matches.npz'
    if not path.exists():
     raw=[minimum_filter(render_depth(pts,c,k,im.shape[:2]),3,mode='constant',cval=np.inf)
          for c,im in zip(p,photos)]
     op,oc=compute(p,k,photos,raw)['two_pairs']
     np.savez_compressed(path,points=op,colors=oc)
    else:
     with np.load(path) as f:op=f['points']
    with np.load(learned) as f: old=f['points']
    with np.load(root/'whole-rgb-five/measured.npz') as f:
     s,r,t,_=fit_similarity(p[:,:3,3],f['input_c2w'][[int(Path(n).stem) for n in names],:3,3])
     truth,hold=f['heldout_depth_m'],f['heldout_c2w']
    valid=np.isfinite(truth)&(truth>0)
    views=[]
    for ref,cam,mask in zip(truth,hold,valid):
     def draw(x):
      return minimum_filter(render_depth(x@r.T*s+t,cam,k,ref.shape),3,mode='constant',cval=np.inf)
     orig,learned,matched=map(draw,(pts,old,op))
     a=np.where(np.isfinite(orig),orig,np.where(np.isfinite(learned),learned,matched))
     b=np.where(np.isfinite(orig),orig,np.where(np.isfinite(matched),matched,learned))
     ac=mask&(np.abs(a-ref)<=.05)
     bc=mask&(np.abs(b-ref)<=.05)
     views.append(dict(reference=int(mask.sum()),covered=int((mask&np.isfinite(a)).sum()),
      learned_first=int(ac.sum()),photo_first=int(bc.sum()),corrected=int((bc&~ac).sum()),regressed=int((ac&~bc).sum())))
    v={'input':list(names),'summary':{k:sum(m[k] for m in views) for k in views[0]},'views':views}
    (o/'report.json').write_text(json.dumps(v,indent=2)+'\n')
    print(json.dumps(v,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","learned","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    main(a.root,a.learned,a.output)
