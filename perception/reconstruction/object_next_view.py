"""Rank candidate camera poses using only observed geometry and calibration."""
import numpy as np


def rank_angles(points, ids, normals, target, observed_centers, candidates, *, min_visible=8):
    """Return geometric overlap/novelty scores; no candidate imagery is read.

    Candidate entries are (world_to_camera, intrinsics, image_shape). Visible
    lower-density points on the requested object serve as a frontier proxy,
    not a prediction of the unseen surface.
    """
    from scipy.spatial import cKDTree

    xyz,ids,normals,seen=map(np.asarray,(points,ids,normals,observed_centers))
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or normals.shape!=xyz.shape
            or ids.shape!=(len(xyz),) or seen.ndim!=2 or seen.shape[1]!=3 or not len(seen)
            or not all(np.isfinite(v).all() for v in (xyz,normals,seen)) or target<=0
            or min_visible<1):
        raise ValueError("Expected finite labeled points, normals, and observed camera centers")
    target_ids=np.flatnonzero(ids==target)
    if len(target_ids)<max(2,min_visible):
        raise ValueError("Not enough measured object points to rank angles")
    obj=xyz[target_ids]
    center=np.median(obj,axis=0)
    rays=seen-center
    length=np.linalg.norm(rays,axis=1)
    if (length<1e-8).any():
        raise ValueError("A camera center coincides with the object center")
    directions=rays/length[:,None]
    norm=normals[target_ids].astype(float)
    norms=np.linalg.norm(norm,axis=1)
    if (norms<1e-8).any():
        raise ValueError("Target normals must be nonzero")
    norm/=norms[:,None]
    witnesses=seen[np.argmin(np.linalg.norm(seen[:,None,:]-obj,axis=-1),axis=0)]
    norm*=np.where(np.einsum("ij,ij->i",norm,witnesses-obj)>=0,1.,-1.)[:,None]
    d,_=cKDTree(obj).query(obj,k=min(5,len(obj)))
    frontier=np.clip(d[:,-1]/max(1e-9,float(np.median(d[:,-1]))),.5,3.)
    local=np.full(len(xyz),-1)
    local[target_ids]=np.arange(len(obj))
    rows=[]
    for i,(pose,k,(h,w)) in enumerate(candidates):
        pose,k=map(np.asarray,(pose,k))
        if (pose.shape!=(3,4) or k.shape!=(3,3) or min(h,w)<1
                or not np.isfinite(pose).all() or not np.isfinite(k).all()
                or not np.allclose(pose[:,:3]@pose[:,:3].T,np.eye(3),atol=1e-5)
                or np.linalg.det(pose[:,:3])<=0):
            raise ValueError("Invalid candidate camera")
        origin=-pose[:,:3].T@pose[:,3]
        delta=origin-center
        length=np.linalg.norm(delta)
        if length<1e-8:
            raise ValueError("Candidate camera coincides with the object center")
        angle=float(np.degrees(np.arccos(np.clip(np.max(directions@(delta/length)),-1,1))))
        q=xyz@pose[:,:3].T+pose[:,3]
        p=q@k.T
        uv=np.divide(p[:,:2],p[:,2,None],out=np.full_like(p[:,:2],np.nan),where=p[:,2,None]>1e-6)
        uv=np.floor(uv+.5)
        in_frame=(q[:,2]>1e-6)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        ix=np.flatnonzero(in_frame)
        u,v=uv[ix].astype(int).T
        pix=v*w+u
        order=np.lexsort((q[ix,2],pix))
        _,heads=np.unique(pix[order],return_index=True)
        winner=ix[order[heads]]
        visible=local[winner[local[winner]>=0]]
        towards=origin-obj[visible]
        # Allow at most a grazing angle, and ignore the back of seen surfaces.
        facing=np.einsum("ij,ij->i",norm[visible],towards)>.15*np.linalg.norm(towards,axis=1)
        visible=visible[facing]
        support=float(frontier[visible].sum()/frontier.sum())
        score=support*np.sin(np.radians(min(angle,90))) if len(visible)>=min_visible else 0.
        rows.append(dict(candidate=i,angle_deg=angle,visible_points=int(len(visible)),
                         overlap=support,score=float(score)))
    return rows
