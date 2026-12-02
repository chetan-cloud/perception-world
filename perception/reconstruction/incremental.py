"""Register a fourth-view reconstruction to a fixed RGB-only seed cloud."""
import numpy as np

from .benchmark import camera_points, fit_similarity, render_depth


def compact_redundant_indices(points, keep):
    """Trim closest neighbors first, retaining a distinct witness per removal.

    The same retained point can witness several deletions, but a witness can
    never itself be deleted. Selection uses only the original cloud.
    """
    points = np.asarray(points)
    if (points.ndim != 2 or points.shape[1] != 3 or not 1 <= keep <= len(points)
            or not np.isfinite(points).all()):
        raise ValueError("Expected finite XYZ points and a valid keep count")
    ids = np.arange(len(points))
    if keep == len(points):
        return ids
    from scipy.spatial import cKDTree

    distances, neighbors = cKDTree(points).query(points, k=2)
    # With co-located points the first hit need not be the query point.
    column = (neighbors[:, 0] == ids).astype(int)
    witness = neighbors[ids, column]
    order = np.lexsort((ids, distances[ids, column]))
    removed = np.zeros(len(points), dtype=bool)
    protected = np.zeros(len(points), dtype=bool)
    remaining = len(points) - keep
    for i in order:
        j = witness[i]
        if protected[i] or removed[j]:
            continue
        removed[i] = True
        protected[j] = True
        remaining -= 1
        if remaining == 0:
            return ids[~removed]
    raise ValueError("Budget requires more removals than nearest witnesses allow")


def camera_to_world(w2c):
    pose = np.eye(4)
    pose[:3, :3] = w2c[:, :3].T
    pose[:3, 3] = -pose[:3, :3] @ w2c[:, 3]
    return pose


def shared_seed_alignment(base, extended, *, count=3, cap=8000):
    """Fit extended world points to baseline world points at shared RGB pixels."""
    if count < 1 or cap < 4:
        raise ValueError("Invalid shared seed subset")
    pairs = [[], []]
    for i in range(count):
        b, e = base["depth"][i], extended["depth"][i]
        if b.shape != e.shape or not np.array_equal(base["image_bounds"][i], extended["image_bounds"][i]):
            raise ValueError("Expected identical model pixel grids for shared seed images")
        x0, y0, x1, y1, *_ = base["image_bounds"][i]
        yy, xx = np.indices(b.shape)
        use = ((xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1) &
               np.isfinite(b) & np.isfinite(e) & (b > 0) & (e > 0))
        for model in (base, extended):
            conf = model["confidence"][i]
            ok = use & np.isfinite(conf)
            if not ok.any():
                raise ValueError("Missing jointly valid shared seed pixels")
            use &= ok & (conf >= np.percentile(conf[ok], 50))
        ys, xs = np.where(use)
        if not len(xs):
            raise ValueError("No shared confident pixels")
        ids = np.linspace(0, len(xs)-1, min(cap, len(xs)), dtype=int)
        y, x = ys[ids], xs[ids]
        for model, z, pair in zip((extended, base), (e,b), pairs):
            pose = camera_to_world(model["world_to_camera"][i])
            q = camera_points(x, y, z[y,x], model["intrinsics"][i])
            pair.append(q @ pose[:3, :3].T + pose[:3,3])
    return fit_similarity(*(np.concatenate(p) for p in pairs))


def _neighbors(points, pose, k, depth, bounds, radius):
    """Sample baseline coverage near each new point in a model camera."""
    q = (points-pose[:3,3]) @ pose[:3,:3]
    p = q @ k.T
    xy = np.divide(p[:,:2], p[:,2,None], out=np.full_like(p[:,:2], -1.), where=p[:,2,None]>0)
    h,w = depth.shape
    x0,y0,x1,y1,*_ = bounds
    visible = ((q[:,2]>0) & (xy[:,0]>=max(0,x0)) & (xy[:,0]<min(w,x1))
               & (xy[:,1]>=max(0,y0)) & (xy[:,1]<min(h,y1)))
    ids = np.flatnonzero(visible)
    x,y = np.rint(xy[ids]).astype(int).T
    offsets = np.arange(-radius,radius+1)
    dy,dx = np.meshgrid(offsets,offsets,indexing="ij")
    xx,yy = x[:,None]+dx.ravel(), y[:,None]+dy.ravel()
    ok = (xx>=max(0,x0)) & (xx<min(w,x1)) & (yy>=max(0,y0)) & (yy<min(h,y1))
    sampled = depth[yy.clip(0,h-1),xx.clip(0,w-1)]
    minimum = np.where(ok,sampled,np.inf).min(axis=1)
    return ids, q[ids,2], minimum


def conservative_merge(base, extended, *, radius=2, relative_margin=.03):
    """Return the unchanged seed cloud plus fourth-view points in uncovered regions."""
    if len(base["depth"]) != 3 or len(extended["depth"]) != 4:
        raise ValueError("Expected three baseline and four extended frames")
    if radius < 0 or relative_margin < 0 or not np.isfinite(relative_margin):
        raise ValueError("Invalid visibility controls")
    original = np.asarray(base["points"])
    scale, rot, trans, residual = shared_seed_alignment(base, extended)
    candidate = extended["points"][extended["source_view"] == 3] @ rot.T * scale + trans
    p4 = camera_to_world(extended["world_to_camera"][3])
    p4[:3,3] = scale * (rot @ p4[:3,3]) + trans
    p4[:3,:3] = rot @ p4[:3,:3]
    k4 = extended["intrinsics"][3]
    z4 = render_depth(original,p4,k4,extended["depth"][3].shape)
    ids, _, old = _neighbors(candidate,p4,k4,z4,extended["image_bounds"][3],radius)
    in_gap = np.zeros(len(candidate),bool)
    in_gap[ids] = ~np.isfinite(old)
    rejected = np.zeros(len(candidate),bool)
    for i in range(3):
        pose, k = camera_to_world(base["world_to_camera"][i]), base["intrinsics"][i]
        old_map = render_depth(original,pose,k,base["depth"][i].shape)
        ids, new, old = _neighbors(candidate,pose,k,old_map,base["image_bounds"][i],radius)
        rejected[ids] |= np.isfinite(old) & (new < old*(1-relative_margin))
    merged = np.concatenate((original,candidate[in_gap & ~rejected]))
    return merged, dict(candidate_points=len(candidate), gap_points=int(in_gap.sum()),
                        accepted_points=len(merged)-len(original),
                        alignment_median_seed_units=float(np.median(residual)),
                        scale=float(scale))
