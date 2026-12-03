"""Five input silhouettes, all other real cameras reserved for scoring;
the published visual hull, bounding box and depth are not consulted."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw


def load_cameras(path):
    cams = []
    for line in next(path.glob("*_par.txt")).read_text().splitlines()[1:]:
        name, *values = line.split()
        k, r, t = np.split(np.array(values, np.float64), [9, 18])
        k, r = k.reshape(3, 3), r.reshape(3, 3)
        cams.append((name, k, r, t, (-r.T @ t)))
    return cams


def read(path, name):
    return cv2.cvtColor(cv2.imread(str(path / name)), cv2.COLOR_BGR2RGB)


def mask(rgb):
    # Published 0.19 intensity seed, with internal shadows sealed only
    # inside closed outer boundaries. Crop boundaries are handled separately.
    m = (rgb.max(2) >= 49).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = ndi.binary_fill_holes(m)
    labels, count = ndi.label(m)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    return m & (sizes[labels] >= max(60, int(sizes.max() * .006)))


def project(points, camera):
    _, k, r, t, _ = camera
    xyz = points @ r.T + t
    uv = xyz @ k.T
    return uv[:, :2] / uv[:, 2:], xyz[:, 2]


def box(inputs):
    mat = np.zeros((3, 3))
    rhs = np.zeros(3)
    for (_, k, r, _, c), m in inputs:
        y, x = np.nonzero(m)
        ray = r.T @ np.linalg.solve(k, [np.median(x), np.median(y), 1])
        n = ray / np.linalg.norm(ray)
        a = np.eye(3) - np.outer(n, n)
        mat += a
        rhs += a @ c
    center = np.linalg.solve(mat, rhs)
    ranges = []
    for (_, k, r, t, _), m in inputs:
        y, x = np.nonzero(m)
        depth = (r @ center + t)[2]
        ranges.append(max(np.ptp(x) / k[0, 0], np.ptp(y) / k[1, 1]) * depth)
    return center, .85 * max(ranges)


def bounds_dist(points, cam, m):
    uv, z = project(points, cam)
    u, v = np.rint(uv).astype(int).T
    h, w = m.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > 0)
    sdf = (cv2.distanceTransform(m.astype('u1'), cv2.DIST_L2, 5)
           - cv2.distanceTransform((~m).astype('u1'), cv2.DIST_L2, 5))
    out = np.full(len(points), np.inf, 'f4')
    out[inside] = sdf[v[inside], u[inside]]
    return out, inside


def surface(points, occ, step):
    faces = []
    axes = np.eye(3)
    centers = points.reshape(*occ.shape, 3)
    for dim in range(3):
        a, b = axes[(dim+1)%3], axes[(dim+2)%3]
        for sign in (-1, 1):
            exposed = occ & ~np.roll(occ, -sign, axis=dim)
            c = centers[exposed] + step/2*sign*axes[dim]
            offsets = step/2*np.array([-a-b, a-b, a+b, -a+b])
            faces.append(c[:,None,:] + offsets[None,:,:])
    return np.concatenate(faces)


def silhouette(quads, cam, shape):
    uv, z = project(quads.reshape(-1, 3), cam)
    uv = np.rint(uv * 16).astype(np.int32).reshape(-1, 4, 2)
    out = np.zeros(shape, np.uint8)
    for polygon in uv[(z.reshape(-1, 4)>0).all(1)]:
        cv2.fillConvexPoly(out, polygon, 1, cv2.LINE_8, shift=4)
    return out.astype(bool)


def score(ref, pred):
    return dict(hit=int((ref & pred).sum()), missing=int((ref & ~pred).sum()),
                excess=int((~ref & pred).sum()))


def summary(rows):
    n = {key:sum(row[key] for row in rows) for key in ['hit','missing','excess']}
    return {**n, 'iou':n['hit']/sum(n.values()), 'recall':n['hit']/(n['hit']+n['missing']),
            'precision':n['hit']/(n['hit']+n['excess'])}


def tint(rgb, pred, ref):
    a = (rgb.astype(np.float32)*.74).astype(np.uint8)
    for m, color in ((pred & ref,[135,220,180]),(ref & ~pred,[255,105,98]),(pred & ~ref,[255,205,91])):
        a[m] = (.32*a[m]+.68*np.array(color)).astype('u1')
    return Image.fromarray(a)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--grid',type=int,default=144)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cams = load_cameras(args.source)
    # Fixed by angular spacing alone, not held-out quality.
    chosen = [0, 3, 6, 9, 12]
    good_file=next(args.source.glob('*_good_silhouette_images.txt'),None)
    good=set(good_file.read_text().split()) if good_file else {c[0] for c in cams}
    inputs = [(cams[i],mask(read(args.source,cams[i][0]))) for i in chosen]
    center, radius = box(inputs)
    n=args.grid
    axis, step = np.linspace(-radius,radius,n,retstep=True,dtype='f4')
    points = (np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),axis=-1).reshape(-1,3)
              + center.astype('f4'))
    distances = np.full(len(points), np.inf, 'f4')
    full = np.zeros(len(points), 'u1')
    for cam, m in inputs:
        d,in_frame=bounds_dist(points,cam,m)
        np.minimum(distances,d,out=distances)
        full += in_frame
    volumes={}
    for name, margin in [('tight_hull',-2),('strict',0),('narrow_fill',2),('wide_fill',4)]:
        volume=((distances >= -margin)&(full>=3)).reshape((n,)*3)
        labels,num=ndi.label(volume)
        # Keep the main connected dinosaur; don't preserve floating islands.
        sizes=np.bincount(labels.ravel());sizes[0]=0
        if not sizes.max():
            raise ValueError('empty reconstruction')
        volume=labels == sizes.argmax()
        if any(np.any(np.take(volume,[0,-1],axis=d)) for d in range(3)):
            raise ValueError('reconstruction hit the grid boundary')
        volumes[name]=(surface(points,volume,step),int(volume.sum()))
    rows={k:[] for k in volumes}
    sample=[1,7,11,14]
    sheet=Image.new('RGB',(1280,770),(18,23,34))
    draw=ImageDraw.Draw(sheet)
    title='Dinosaur' if cams[0][0].startswith('dino') else 'Temple'
    draw.text((18,14),f'{title} · five-view hull vs. real withheld photos',fill='white')
    for col, label in enumerate(['Withheld photo','Strict five-view hull','Narrow gap fill (+2 px)']):
        draw.text((col*420+18,45),label,fill='white')
    for i,cam in enumerate(cams):
        if i in chosen or cam[0] not in good:
            continue
        rgb=read(args.source,cam[0])
        ref=mask(rgb)
        predictions={}
        for name,(quads,_) in volumes.items():
            pred=silhouette(quads,cam,ref.shape)
            predictions[name]=pred
            rows[name].append(dict(camera=cam[0],**score(ref,pred)))
        if i in sample:
            j=sample.index(i)
            for k,im in enumerate([Image.fromarray(rgb),tint(rgb,predictions['strict'],ref),tint(rgb,predictions['narrow_fill'],ref)]):
                im.thumbnail((399,152),Image.Resampling.LANCZOS)
                sheet.paste(im,(k*420+18,j*163+72))
            draw.text((23,j*163+75),cam[0],fill='white')
    draw.text((18,737),'Green: matches silhouette   |   Red: missing object   |   Yellow: fill spills outside silhouette',fill='white')
    sheet.save(args.output/(title+' - five photo gap test.png'))
    np.savez_compressed(args.output/'five-view-surfaces.npz', **{k:v[0] for k,v in volumes.items()})
    report=dict(input_frames=[cams[i][0] for i in chosen], excluded_scoring_frames=sorted(set(c[0] for c in cams)-good),
                voxel_m=step,
                results={name: dict(voxels=volumes[name][1],quads=len(volumes[name][0]),**summary(r), by_frame=r)
                         for name,r in rows.items()})
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{a:v for a,v in row.items() if a!='by_frame'} for k,row in report['results'].items()},indent=2))


if __name__=='__main__':
    main()
