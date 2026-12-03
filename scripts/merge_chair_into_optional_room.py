"""Register the optional chair preview into existing viewer coordinates."""
import argparse
from pathlib import Path
import numpy as np
from perception.reconstruction.benchmark import fit_similarity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    g=a.room/'generation'
    with np.load(a.room/'verified/geometry.npz') as f:
        orig,first=f['poses'],list(f['image_names'])
    with np.load(a.room/'learned-depth-check/sweep-fifth-4675-rgb/geometry.npz') as f:
        next_run,next_names=f['poses'],list(f['image_names'])
    with np.load(g/'ref-cameras.npz') as f: refs=f['centers']
    s,R,t,_=fit_similarity(orig[:,:3,3],refs)
    common=sorted(set(first)&set(next_names))
    s2,R2,t2,_=fit_similarity(orig[[first.index(n) for n in common],:3,3],
                              next_run[[next_names.index(n) for n in common],:3,3])
    with np.load(g/'chair-source-depth/chair-source-3.npz') as f:xyz,rgb=f['points'],f['colors']
    xyz=((xyz-t)@R/s)@R2.T*s2+t2
    with np.load(g/'shared-floor-rug/table-and-floor-in-viewer-coordinates.npz') as f:
        p,c=f['points'],f['colors']
    np.savez_compressed(a.out,points=np.r_[p,xyz],colors=np.r_[c,rgb])
    print(f'Original optional surface {len(p)} points, added optional chair {len(xyz)}')


if __name__=='__main__':main()
