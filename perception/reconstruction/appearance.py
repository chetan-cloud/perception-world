"""Lightweight masked appearance proposals; not evidence that geometry may move."""
from collections import Counter

import numpy as np
from PIL import Image,ImageFilter


def signatures(rgb, ids, *, min_pixels=80):
    rgb,ids=map(np.asarray,(rgb,ids))
    if rgb.shape!=(*ids.shape,3) or ids.ndim!=2 or rgb.dtype!=np.uint8:
        raise ValueError("Expected RGB uint8 data and a pixel-label grid")
    out={}
    for ident in np.unique(ids[ids>0]):
        # A two-pixel inset avoids capturing the silhouette's background color.
        m=Image.fromarray(np.uint8(ids==ident)*255).filter(ImageFilter.MinFilter(5))
        patch=rgb[np.asarray(m)>0].astype(float)
        intensity=patch.sum(axis=1,keepdims=True)
        use=intensity[:,0]>=30
        if use.sum()<min_pixels:
            continue
        rg=(patch[use,:2]/intensity[use])*11
        xy=np.floor(rg).astype(int).clip(0,10)
        frac=rg-xy
        hist=np.zeros((12,12))
        for dx in (0,1):
            for dy in (0,1):
                wx=frac[:,0] if dx else 1-frac[:,0]
                wy=frac[:,1] if dy else 1-frac[:,1]
                np.add.at(hist,(xy[:,0]+dx,xy[:,1]+dy),wx*wy)
        out[int(ident)]=np.sqrt(hist.ravel()/hist.sum())
    return out


def propose(incoming, references, *, minimum=.82, margin=.10):
    """Require a clear winner across objects, then discard conflicting claims."""
    pool={}
    for view in references:
        for obj,descriptor in view.items():
            pool.setdefault(obj,[]).append(descriptor)
    result={}
    for local,sig in incoming.items():
        candidates=sorted((max(float(sig@r) for r in options),stable)
                          for stable,options in pool.items())
        if len(candidates)<2:
            continue
        score,stable=candidates[-1]
        if score>=minimum and score-candidates[-2][0]>=margin:
            result[local]=stable
    count=Counter(result.values())
    return {k:v for k,v in result.items() if count[v]==1}
