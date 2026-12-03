"""Five-photo RGB-only gap completion and withheld-depth A/B benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.spatial import Delaunay

from perception.reconstruction.benchmark import (
    TUM_FR3_K, camera_points, depth_regions, fit_similarity, render_depth,
)


def local_surface(depth, *, max_edge_px=12, max_relative_span=.035):
    """Sample short, depth-coherent triangles at interior missing pixel centers."""
    yy, xx = np.nonzero(np.isfinite(depth) & (depth > 0))
    xy = np.stack((xx, yy), axis=-1)
    if len(xy) < 3 or np.linalg.matrix_rank(xy - xy[0]) < 2:
        return np.empty((0, 2), dtype=int), np.empty(0)
    mesh = Delaunay(xy)
    verts = xy[mesh.simplices].astype(float)
    z = depth[yy, xx][mesh.simplices]
    edges = np.linalg.norm(verts - np.roll(verts, 1, axis=1), axis=-1)
    good = (edges.max(1) <= max_edge_px) & (np.ptp(z, axis=1) <= z.min(1)*max_relative_span)
    # Reject thin triangles and unsupported exterior pixels.
    good &= np.abs(np.linalg.det(verts[:, 1:] - verts[:, :1])) >= .18 * edges.max(1)**2
    y, x = np.where(~(np.isfinite(depth) & (depth > 0)))
    uv = np.stack((x, y), axis=-1)
    face = mesh.find_simplex(uv)
    ok = (face >= 0) & good[face]
    face, uv = face[ok], uv[ok]
    xf = mesh.transform[face]
    b = np.einsum("nij,nj->ni", xf[:, :2], uv - xf[:, 2])
    weights = np.column_stack((b, 1 - b.sum(1)))
    return uv, 1 / np.sum(weights / z[face], axis=1)


def project(points, pose, k, shape):
    h, w = shape
    xyz = (points-pose[:3, 3]) @ pose[:3, :3]
    z = xyz[:, 2]
    p = xyz @ k.T
    uv = p[:, :2] / np.where(z[:, None]>1e-9, z[:, None], 1.)
    keep = (z>1e-9) & (uv[:,0]>=-.5) & (uv[:,0]<w-.5) & (uv[:,1]>=-.5) & (uv[:,1]<h-.5)
    return np.flatnonzero(keep), np.floor(uv[keep]+.5).astype(int), z[keep]


def complete(points, poses, rgbs, k, *, edge=12):
    """Only use original RGB and original geometry; never use evaluation data."""
    if not 2 <= len(poses) <= 5 or len(poses) != len(rgbs):
        raise ValueError("Require 2–5 registered input photos")
    shape = rgbs[0].shape[:2]
    raw = [render_depth(points, cam, k, shape) for cam in poses]
    add, colors, counts = [], [], []
    for i, (depth, cam, rgb) in enumerate(zip(raw, poses, rgbs)):
        uv, z = local_surface(depth, max_edge_px=edge)
        u,v = uv.T
        world = camera_points(u, v, z, k) @ cam[:3, :3].T + cam[:3, 3]
        rgb_src = rgb[v,u]
        matches, veto = np.zeros(len(z), bool), np.zeros(len(z), bool)
        scene_scale = np.median(depth[np.isfinite(depth)])
        for j, other in enumerate(poses):
            if i == j or np.linalg.norm(other[:3,3]-cam[:3,3]) < .02*scene_scale:
                continue
            idx, xy, zj = project(world, other, k, shape)
            u2,v2 = xy.T
            # Check the original cloud at the rounded target pixel; do not use filled pixels.
            anchor = raw[j][v2,u2]
            observed = np.isfinite(anchor)
            delta = zj[observed] - anchor[observed]
            near = abs(delta) <= .025*zj[observed]
            diff = abs(rgb_src[idx].astype(float) - rgbs[j][v2,u2].astype(float)).mean(1)
            matches[idx[observed]] |= near & (diff[observed] <= 24.)
            # A foreground prediction in space another view saw through is contradicted.
            veto[idx[observed]] |= delta < -.04*zj[observed]
        keep = matches & ~veto
        add.append(world[keep]); colors.append(rgb_src[keep])
        counts.append(dict(proposed=len(z), accepted=int(keep.sum())))
    return np.concatenate(add), np.concatenate(colors), counts


def paint(points, colors, cam, k, shape):
    h,w = shape
    idx, uv, z = project(points, cam, k, shape)
    u, v = uv.T
    pixel = v*w+u
    order = np.lexsort((idx, z, pixel))
    _, first = np.unique(pixel[order], return_index=True)
    winner = order[first]
    rgb = np.full((h*w,3), (19,21,27), dtype=np.uint8)
    rgb[pixel[winner]] = colors[idx[winner]]
    depth = np.full(h*w, np.inf)
    depth[pixel[winner]] = z[winner]
    return rgb.reshape(h,w,3), depth.reshape(h,w)


def score(before, after, truth):
    valid = np.isfinite(truth) & (truth > 0)
    b = np.abs(before-truth, where=valid, out=np.full_like(before, np.inf))
    a = np.abs(after-truth, where=valid, out=np.full_like(after, np.inf))
    filled = valid & ~np.isfinite(before) & np.isfinite(after)
    coverage = lambda z: float(np.isfinite(z[valid]).mean())
    return dict(
        measured=int(valid.sum()),
        raw_coverage=coverage(before), completed_coverage=coverage(after),
        raw_within_5cm=float((b[valid]<=.05).mean()),
        completed_within_5cm=float((a[valid]<=.05).mean()),
        new_pixels=int(filled.sum()), new_within_5cm=int((filled & (a<=.05)).sum()),
        new_within_10cm=int((filled & (a<=.10)).sum()),
        prior_correct_lost=int(((b<=.05)&(a>.05)).sum()),
        prior_wrong_corrected=int((valid & np.isfinite(before) & (b>.05) & (a<=.05)).sum()),
    )


def splat_rgb(rgb, depth):
    """Use the same 3×3 nearest-depth rule as the score."""
    h,w=depth.shape
    z = np.pad(depth,1,constant_values=np.inf)
    c = np.pad(rgb,((1,1),(1,1),(0,0)))
    candidates = [(dy,dx) for dy in range(3) for dx in range(3)]
    choice = np.stack([z[dy:dy+h,dx:dx+w] for dy,dx in candidates]).argmin(0)
    out = rgb.copy()
    for j,(dy,dx) in enumerate(candidates):
        mask = (choice==j) & np.isfinite(z[dy:dy+h,dx:dx+w])
        out[mask] = c[dy:dy+h,dx:dx+w][mask]
    return out


def preview(path, rgb0, rgb1, z0, z1, photo, view, result, radius_result):
    # Blur is an explicitly non-geometric preview underlay, not new depth.
    has = np.isfinite(z1)
    weight = gaussian_filter(has.astype(float), 13)
    smoothed = np.stack([gaussian_filter(rgb1[:,:,c]*has.astype(float), 13)
                         for c in range(3)], axis=-1)
    color = smoothed / np.maximum(weight[:,:,None], 1e-6)
    alpha = (.40*np.clip(weight/.22,0,1))[:,:,None]
    blur = np.uint8(color*alpha + np.array([19,21,27])*(1-alpha))
    blurred = np.where(has[:,:,None],rgb1,blur)
    fill = rgb1.copy()
    fill[has] = (.32*fill[has]).astype(np.uint8)
    fill[has & (z1 < z0)] = (76,232,222)
    panels = [photo, fill, rgb0, blurred, splat_rgb(rgb0,z0), splat_rgb(rgb1,z1)]
    titles = ['One of the five input photos', 'Teal = added / changed depth',
              'Raw cloud: one-pixel dots', 'Completed + blur: one-pixel dots',
              'Raw cloud: larger dots', 'Completed: larger dots']
    h,w=photo.shape[:2]
    card = Image.new("RGB",(w*2+48,h*3+235),(14,17,24))
    d = ImageDraw.Draw(card)
    big = ImageFont.truetype("DejaVuSans.ttf",29)
    small = ImageFont.truetype("DejaVuSans.ttf",20)
    d.text((16,13),"Five-photo reconstruction: visible-surface fill",fill=(234,239,246),font=big)
    d.text((16,50),f"Matched depth within 5 cm: {result['raw_within_5cm']:.1%} → "
           f"{result['completed_within_5cm']:.1%} across five withheld views",fill=(179,195,215),font=small)
    d.text((16,76),f"Larger dots: {radius_result['raw_within_5cm']:.1%} → "
           f"{radius_result['completed_within_5cm']:.1%}",fill=(179,195,215),font=small)
    for n,(panel,title) in enumerate(zip(panels,titles)):
        x=16+(n%2)*(w+16); y=108+(n//2)*(h+40)
        d.text((x,y),title,fill=(225,232,243),font=small)
        card.paste(Image.fromarray(panel),(x,y+27))
    d.text((16, h*3+207),f"Render panels: withheld camera {view+1}/5. Blur has no geometry.",
           fill=(179,195,215),font=small)
    card.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture",type=Path)
    p.add_argument("baseline",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--edge",type=float,default=12)
    a=p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with np.load(a.baseline,allow_pickle=False) as f:
        points,colors,poses,names=(f[k] for k in ["points","colors","camera_to_world","image_names"])
    if set(names) != {p.name for p in (a.fixture/"input_rgb").glob("*.png")}:
        raise ValueError("Only the registered fixture RGBs may be used")
    rgbs = [np.array(Image.open(a.fixture/"input_rgb"/name).convert("RGB")) for name in names]
    new, new_rgb, counts = complete(points,poses,rgbs,TUM_FR3_K,edge=a.edge)
    np.savez_compressed(a.output/"completion.npz",points=new,colors=new_rgb)
    # Read withheld data only now: never used to select, place or color completion.
    with np.load(a.fixture/"measured.npz",allow_pickle=False) as f:
        s,r,t,_ = fit_similarity(poses[:,:3,3], f["input_c2w"][[int(Path(n).stem) for n in names],:3,3])
        truth, cams = f["heldout_depth_m"],f["heldout_c2w"]
    pts, fills = points @ r.T * s + t, new @ r.T * s + t
    opts = [(pts,colors),(np.concatenate((pts,fills)),np.concatenate((colors,new_rgb)))]
    renders = [[paint(x,c,cam,TUM_FR3_K,d.shape) for cam,d in zip(cams,truth)] for x,c in opts]
    before,after = [np.stack([z for _,z in row]) for row in renders]
    result = score(before,after,truth)
    stats = dict(config=dict(max_edge_px=a.edge),inputs=len(rgbs),raw_samples=len(pts),
                 new_samples=len(fills),by_input=counts,exact=result,
                 radius_1=score(*(minimum_filter(z,size=(1,3,3)) for z in (before,after)),truth),
                 by_heldout=[score(b,a,t) for b,a,t in zip(before,after,truth)])
    regions = [depth_regions(t) for t in truth]
    for key, label in enumerate(("interior", "edge_or_missing_neighbor")):
        mask=np.stack([v[key] for v in regions])
        if mask.any():
            stats[label]=score(before,after,np.where(mask,truth,0))
    (a.output/"report.json").write_text(json.dumps(stats,indent=2)+"\n")
    i=len(cams)//2
    preview(a.output/"five-photo-surface-comparison.png",renders[0][i][0],
            renders[1][i][0],before[i],after[i],rgbs[len(rgbs)//2],i,result,stats["radius_1"])
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()
