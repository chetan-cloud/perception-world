"""Experimental, labeled, fixed-size fusion of already registered 3D surfaces."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BACKGROUND = 0
UNASSIGNED = -1


@dataclass(frozen=True)
class ObjectCloud:
    """Shared world coordinates with point-level instance IDs and evidence weights."""
    xyz: np.ndarray
    ids: np.ndarray
    normals: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        xyz, ids = np.asarray(self.xyz, float), np.asarray(self.ids)
        normals, weights = np.asarray(self.normals, float), np.asarray(self.weights, float)
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or ids.shape != xyz.shape[:1]
                or normals.shape != xyz.shape or weights.shape != ids.shape
                or not np.issubdtype(ids.dtype, np.signedinteger)
                or (ids < UNASSIGNED).any() or not np.isfinite(xyz).all()
                or not np.isfinite(weights).all() or (weights <= 0).any()
                or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-5)):
            raise ValueError("Expected finite XYZ, signed IDs, unit normals, and positive weights")
        for name, array in zip(("xyz","ids","normals","weights"), (xyz,ids,normals,weights)):
            object.__setattr__(self, name, array)

    def select(self, instance_id):
        keep = self.ids == instance_id
        return ObjectCloud(self.xyz[keep], self.ids[keep], self.normals[keep], self.weights[keep])

    def save(self, path):
        with Path(path).open("xb") as out:
            np.savez_compressed(out, xyz=self.xyz, ids=self.ids, normals=self.normals,
                                weights=self.weights)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(*(a[k] for k in ("xyz","ids","normals","weights")))


def _nearest_distinct(base, view):
    """Find two nearest instance distances, not just two nearest samples."""
    from scipy.spatial import cKDTree

    n = len(view.xyz)
    nearest = np.full(n, np.inf)
    runner = np.full(n, np.inf)
    point = np.full(n, -1)
    for instance in np.unique(base.ids[base.ids >= BACKGROUND]):
        pool = np.flatnonzero(base.ids == instance)
        dist, jj = cKDTree(base.xyz[pool]).query(view.xyz)
        best = dist < nearest
        runner = np.where(best, nearest, np.minimum(runner,dist))
        nearest = np.minimum(nearest,dist)
        point[best] = pool[jj[best]]
    return point, nearest, runner


def _reverse_support(base, projection, radius):
    """Count one reverse vote per visible stored pixel and instance."""
    w2c,k,depth,labels = map(np.asarray,projection)
    if (w2c.shape!=(3,4) or k.shape!=(3,3) or depth.ndim!=2 or labels.shape!=depth.shape
            or not np.isfinite(w2c).all() or not np.isfinite(k).all()
            or not np.issubdtype(labels.dtype,np.signedinteger) or (labels < UNASSIGNED).any()):
        raise ValueError("Expected a camera and matching observed depth and signed label grids")
    h,w = depth.shape
    q = base.xyz @ w2c[:,:3].T + w2c[:,3]
    p = q @ k.T
    uv = np.divide(p[:,:2],p[:,2,None],out=np.full_like(p[:,:2],np.nan),
                   where=p[:,2,None]>1e-6)
    uv = np.floor(uv+.5)
    use = (base.ids>BACKGROUND) & (q[:,2]>1e-6) & (
        (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h))
    ix = np.flatnonzero(use)
    x,y = uv[ix].astype(int).T
    z = q[ix,2]
    pix = y*w+x
    order = np.lexsort((z,pix,base.ids[ix]))
    rows = np.column_stack((base.ids[ix],pix))
    _,first = np.unique(rows[order],axis=0,return_index=True)
    keep = order[first]
    ix,x,y,z = ix[keep],x[keep],y[keep],z[keep]
    observed = depth[y,x]
    seen = np.isfinite(observed) & (observed>0) & (z<=observed+radius)
    near = seen & (abs(z-observed)<=radius)
    store, votes = Counter(map(int,base.ids[ix[seen]])),Counter(
        (int(o),int(v)) for o,v in zip(base.ids[ix[near]],labels[y[near],x[near]]) if v>BACKGROUND)
    return store,votes


def fuse_view(base, view, *, radius, separation, min_support=3, min_fraction=.75,
              normal_agreement=.95, separate_identity=False, reverse_projection=None,
              appearance_hints=None):
    """Match view-local labels to stable IDs and refine overlaps at fixed size.

    Labels: 0 is background; -1 is unknown. New or ambiguous instances remain
    unresolved rather than getting duplicate IDs. Both clouds must already be
    aligned. The distance parameters use their scene units, not assumed meters.
    The opt-in separate identity rule votes by spatial support alone; every
    point update still requires both spatial and normal agreement.
    With reverse_projection=(w2c,K,depth,labels), proposed matches must also
    receive the same minimum support from visible stored pixels.
    """
    if (not np.isfinite([radius,separation,min_fraction,normal_agreement]).all()
            or not 0 < radius or not 0 <= separation < radius or min_support < 1
            or not .5 < min_fraction <= 1 or not 0 < normal_agreement <= 1):
        raise ValueError("Invalid fusion controls")
    if appearance_hints is not None and reverse_projection is None:
        raise ValueError("Appearance hints require the reverse geometry veto")
    point, dist, rival = _nearest_distinct(base,view)
    owner = np.full(len(view.xyz),UNASSIGNED)
    proposed = np.flatnonzero(point >= 0)
    owner[proposed] = base.ids[point[proposed]]
    spatial_match = (dist <= radius) & (rival > dist + separation)
    normal_ok = np.zeros(len(view.xyz),dtype=bool)
    normal_ok[proposed] = (np.abs(np.einsum("ij,ij->i",view.normals[proposed],
                                          base.normals[point[proposed]])) >= normal_agreement)
    confident = spatial_match & normal_ok
    identity_support = spatial_match if separate_identity else confident
    mapping = {}
    local_ids = np.unique(view.ids[view.ids > BACKGROUND])
    for local in local_ids:
        cloud = view.ids == local
        if appearance_hints is not None:
            stable=appearance_hints.get(int(local),UNASSIGNED)
            safe=cloud & confident & (owner==stable)
            if stable>BACKGROUND and np.unique(point[safe]).size>=min_support:
                mapping[int(local)]=int(stable)
            continue
        supporting = cloud & identity_support
        votes = owner[supporting]
        if votes.size:
            options, counts = np.unique(votes,return_counts=True)
            k = np.argmax(counts)
            if (options[k] > BACKGROUND
                    and len(np.unique(point[supporting & (owner == options[k])])) >= min_support
                    and counts[k] >= min_fraction*cloud.sum()):
                mapping[int(local)] = int(options[k])
    claims = Counter(mapping.values())
    mapping = {k:v for k,v in mapping.items() if claims[v]==1}
    if reverse_projection is not None:
        seen,votes = _reverse_support(base,reverse_projection,radius)
        mapping = {k:v for k,v in mapping.items()
                   if votes[v,k]>=min_support and votes[v,k]>=min_fraction*seen[v]}

    assigned = np.full(len(view.xyz),UNASSIGNED)
    assigned[view.ids == BACKGROUND] = BACKGROUND
    for local, stable in mapping.items():
        assigned[view.ids == local] = stable
    eligible = np.flatnonzero(confident & (assigned >= BACKGROUND) & (assigned == owner))
    # Use at most one observation per stored sample from this view. Prefer the
    # closest candidate, then the most reliable, then the original input order.
    order = eligible[np.lexsort((eligible,-view.weights[eligible],dist[eligible],point[eligible]))]
    targets, first = np.unique(point[order],return_index=True)
    new = order[first]
    xyz, weights = base.xyz.copy(), base.weights.copy()
    total = weights[targets] + view.weights[new]
    if not np.isfinite(total).all():
        raise ValueError("Fusion weights overflow")
    mix = view.weights[new] / total
    xyz[targets] = (1.-mix[:,None])*xyz[targets] + mix[:,None]*view.xyz[new]
    weights[targets] = total
    report = dict(assignments=mapping, unresolved=[int(k) for k in local_ids if k not in mapping],
                  updated=int(len(targets)), point_count=len(xyz))
    if separate_identity or appearance_hints is not None:
        report["updated_by_view_label"] = dict(
            Counter(map(int,view.ids[new]))
        )
    return ObjectCloud(xyz,base.ids.copy(),base.normals.copy(),weights),report


def cloud_from_labeled_geometry(asset, labels, *, depth_edge_fraction=.03,
                                normal_method="cross"):
    """Lift pre-aligned model-grid labels onto saved reconstruction points.

    The input label grid must use the model depth grid, not original RGB
    coordinates. Missing normals and depth/label boundaries become unknown.
    The opt-in "plane" method fits a strict same-label 7 by 7 patch.
    This adapter does not run segmentation or align different reconstructions.
    """
    xyz = np.asarray(asset["points"],float)
    source = np.asarray(asset["source_view"])
    depth = np.asarray(asset["depth"])
    cams = np.asarray(asset["world_to_camera"])
    intrinsics = np.asarray(asset["intrinsics"])
    bounds = np.asarray(asset["image_bounds"])
    labels = np.asarray(labels)
    if normal_method not in ("cross","plane"):
        raise ValueError("Choose the cross or plane normal estimator")
    radius = 3 if normal_method == "plane" else 1
    if (depth.ndim != 3 or labels.shape != depth.shape
            or any(n < 2*radius+1 for n in depth.shape[1:])
            or not np.issubdtype(labels.dtype,np.signedinteger)
            or (labels < UNASSIGNED).any() or source.shape != (len(xyz),)
            or not np.issubdtype(source.dtype,np.integer)
            or (source < 0).any() or (source >= len(depth)).any()
            or not np.isfinite(depth_edge_fraction) or not 0 < depth_edge_fraction < 1):
        raise ValueError("Invalid model-grid depth, labels or source indices")
    ids = np.full(len(xyz),UNASSIGNED,dtype=labels.dtype)
    normals = np.tile([0.,0.,1.],(len(xyz),1))
    weights = np.ones(len(xyz))
    height,width = depth.shape[1:]
    if normal_method == "plane":
        gy,gx = np.mgrid[-radius:radius+1,-radius:radius+1]
        dx,dy = gx.ravel(),gy.ravel()
    else:
        dx,dy = [-1,1,0,0],[0,0,-1,1]
    for i in range(len(depth)):
        pick = np.flatnonzero(source==i)
        rot, trans = cams[i,:,:3], cams[i,:,3]
        q = xyz[pick] @ rot.T + trans
        proj = q @ intrinsics[i].T
        uv = np.divide(proj[:,:2],proj[:,2,None],out=np.full_like(proj[:,:2],np.nan),
                       where=proj[:,2,None]>1e-6)
        uv = np.floor(uv+.5)
        x0,y0,x1,y1,*_ = bounds[i]
        valid = ((uv[:,0]>=max(radius,x0+radius)) & (uv[:,0]<min(width-radius,x1-radius))
                 & (uv[:,1]>=max(radius,y0+radius)) & (uv[:,1]<min(height-radius,y1-radius)))
        vv = np.flatnonzero(valid)
        x,y = uv[vv].astype(int).T
        xx = x[:,None] + dx
        yy = y[:,None] + dy
        z = depth[i,y,x]
        patches = depth[i,yy,xx]
        require = (np.isfinite(z) & (z>0)
                   & np.all(np.isfinite(patches) & (patches>0),axis=1)
                   & np.all(abs(patches-z[:,None]) <= depth_edge_fraction*z[:,None],axis=1)
                   & (abs(q[vv,2]-z) <= 1e-4*z)
                   & (labels[i,y,x] >= BACKGROUND)
                   & np.all(labels[i,yy,xx] == labels[i,y,x,None],axis=1))
        if not require.any():
            continue
        xx,yy,patches=xx[require],yy[require],patches[require]
        rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1) @ np.linalg.inv(intrinsics[i]).T
        neighbors = rays*patches[...,None]
        if normal_method == "plane":
            local = neighbors-neighbors.mean(axis=1,keepdims=True)
            eig,vec = np.linalg.eigh(local.transpose(0,2,1) @ local / local.shape[1])
            # Reject thick or effectively one-dimensional neighborhoods.
            good = ((eig[:,1]>1e-12) & (eig[:,0]<=.10*eig[:,1])
                    & (eig[:,0]<=(.003*z[require])**2))
            n = vec[:,:,0] @ rot
            length = np.ones(len(n))
        else:
            n = np.cross(neighbors[:,1]-neighbors[:,0],neighbors[:,3]-neighbors[:,2]) @ rot
            length = np.linalg.norm(n,axis=1)
            good = np.isfinite(length) & (length>1e-12)
        idx = pick[vv[require][good]]
        normals[idx] = n[good]/length[good,None]
        ids[idx] = labels[i,y[require][good],x[require][good]]
    return ObjectCloud(xyz,ids,normals,weights)
