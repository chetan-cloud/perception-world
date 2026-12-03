"""Partial object meshes from a reference photo, instance masks, and the five-view cloud."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, minimum_filter
from scipy.spatial import Delaunay, QhullError
from scipy.special import expit, softmax

from perception.reconstruction.benchmark import camera_points, render_depth, fit_similarity
from scripts.mipnerf_room_bench import camera_pose, name, accuracy
from scripts.mipnerf_dark_seed import seed_plane
from scripts.observed_surface_bench import paint, project, splat_rgb

COCO = {39:"bottle",40:"wine glass",41:"cup",45:"bowl",
        56:"chair",57:"couch",58:"potted plant",59:"bed",60:"table",62:"TV",
        64:"mouse",66:"keyboard",67:"phone",73:"book",77:"teddy bear",78:"hair dryer"}
PALETTE=np.array([[235,135,125],[114,205,226],[251,201,124],[136,222,164],
                  [201,168,239],[240,170,216],[224,226,113],[105,186,233]],np.uint8)


def masks(image, session, *, confidence=.30):
    """Decode the Kalray export of YOLOv8n-seg (separate raw heads and prototypes)."""
    import cv2
    h,w=image.shape[:2]
    scale=min(640/w,640/h)
    ww,hh=round(w*scale),round(h*scale)
    top,left=(640-hh)//2,(640-ww)//2
    canvas=np.full((640,640,3),114,np.uint8)
    canvas[top:top+hh,left:left+ww]=cv2.resize(image,(ww,hh),interpolation=cv2.INTER_LINEAR)
    tensor=canvas.transpose(2,0,1)[None].astype(np.float32)/255
    arr=session.run(None,{session.get_inputs()[0].name:tensor})
    proto=arr[0][0]
    seg={a.shape[-1]:a[0] for a in arr[1:] if a.shape[1]==32}
    boxes=[]; scores=[]; cls=[]; coefficients=[]
    for p in [a[0] for a in arr[1:] if a.shape[1]==144]:
        side=p.shape[-1]
        stride=640/side
        y,x=np.indices((side,side))
        grid=np.stack((x,y),axis=-1).reshape(-1,2)+.5
        flat=p.reshape(144,-1).T
        prob=expit(flat[:,64:])
        ix=np.flatnonzero(prob.max(1)>=confidence)
        if not len(ix):continue
        center=grid[ix]
        dist=softmax(flat[ix,:64].reshape(-1,4,16),axis=-1)@np.arange(16)
        xy0=(center-dist[:,:2])*stride
        xy1=(center+dist[:,2:])*stride
        boxes.extend(np.c_[xy0,xy1-xy0].tolist())
        scores.extend(prob[ix].max(1).tolist())
        cls.extend(prob[ix].argmax(1).tolist())
        coefficients.extend(seg[side].reshape(32,-1).T[ix])
    labels=np.zeros((h,w),np.int16)
    found=[]
    keep=[]
    for cat in sorted(set(cls)):
        ids=np.flatnonzero(np.array(cls)==cat)
        keep.extend(ids[i] for i in np.ravel(cv2.dnn.NMSBoxes(
            [boxes[j] for j in ids],[scores[j] for j in ids],confidence,.5)))
    yy,xx=np.indices((640,640))
    for j in sorted(keep,key=lambda i:-scores[i]):
        x,y,w0,h0=boxes[j]
        mask=coefficients[j]@proto.reshape(32,-1)
        up=cv2.resize(mask.reshape(160,160),(640,640),interpolation=cv2.INTER_LINEAR)
        safe=(xx>=x)&(xx<x+w0)&(yy>=y)&(yy<y+h0)&(up>0)
        region=cv2.resize(safe[top:top+hh,left:left+ww].astype(np.uint8),(w,h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        region &= labels==0
        if region.sum()<380:continue
        idx=len(found)+1
        labels[region]=idx
        found.append(dict(id=idx,category=int(cls[j]),label=COCO.get(cls[j],str(cls[j])),
                          confidence=float(scores[j]),pixels=int(region.sum())))
    return labels,found


def owner_links(labels,depths,poses,k,anchor):
    """Associate same-view instance IDs by reciprocal projected depth/label overlap."""
    ref=labels[anchor]
    members={}
    h,w=ref.shape
    for j,lv in enumerate(labels):
        if j==anchor:continue
        overlaps={}
        for src,tgt in ((anchor,j),(j,anchor)):
            d=depths[src]
            y,x=np.where((labels[src]>0)&np.isfinite(d))
            local=camera_points(x,y,d[y,x],k)
            pts=local@poses[src,:3,:3].T+poses[src,:3,3]
            idx,uv,z=project(pts,poses[tgt],k,(h,w))
            tx,ty=uv.T
            a,b=labels[src][y[idx],x[idx]],labels[tgt][ty,tx]
            target_z=depths[tgt][ty,tx]
            match=(b>0)&(abs(target_z-z)<.025*z)
            ids,counts=np.unique(np.stack((a[match],b[match]),axis=-1),axis=0,return_counts=True)
            accum={}
            for (x0,y0),n in zip(ids,counts):
                if x0 not in accum or n>accum[x0][1]:accum[int(x0)]=(int(y0),int(n))
            overlaps[(src,tgt)]=accum
        for obj,(other,n) in overlaps[(anchor,j)].items():
            back,n2=overlaps[(j,anchor)].get(other,(-1,0))
            if back==obj and min(n,n2)>=32:
                members[(obj,j)]=other
    return members


def tessellate(region,z,*,cap=22):
    """Conservative 2D triangulation: never cover a pixel outside this instance."""
    trusted=region & np.isfinite(z)
    y,x=np.indices(region.shape)
    good=trusted&(((x%3)==0)&((y%3)==0))
    yy,xx=np.where(good)
    if len(yy)<18:return None
    uv=np.c_[xx,yy]
    try:mesh=Delaunay(uv)
    except QhullError:return None
    f=mesh.simplices
    edges=np.linalg.norm(uv[f]-uv[np.roll(f,1,axis=1)],axis=-1)
    depth=z[yy,xx][f]
    keep=(edges.max(1)<=cap)&(np.ptp(depth,axis=1)<=.038*depth.min(1))
    # No face can cross a label, even a small hole or a thin occluder.
    y0,x0=np.min(uv,axis=0)[::-1]
    y1,x1=np.max(uv,axis=0)[::-1]+1
    by,bx=np.mgrid[y0:y1,x0:x1]
    at=mesh.find_simplex(np.c_[bx.ravel(),by.ravel()])
    touched=np.unique(at[(at>=0)&~region[by,bx].ravel()])
    keep[touched]=False
    return uv,f[keep]


def tabletop_depth(patch, depth):
    """Propose only a well-supported plane within a detected tabletop segment."""
    yy,xx=np.where(patch & np.isfinite(depth))
    if len(xx)<160:return depth
    rng=np.random.default_rng(919)
    take=rng.choice(len(xx),size=min(2400,len(xx)),replace=False)
    a=np.c_[xx[take],yy[take]]
    model=seed_plane(a,depth[yy[take],xx[take]],rng)
    if model is None:return depth
    y,x=np.where(patch & ~np.isfinite(depth))
    inside,inv=model(np.c_[x,y])
    keep=inside & (inv>0)
    new=depth.copy()
    new[y[keep],x[keep]]=1/inv[keep]
    return new


def build_mesh(images,depths,labels,poses,k,anchor,links,categories):
    rgb,cam,d,ids=images[anchor],poses[anchor],depths[anchor],labels[anchor]
    h,w=d.shape
    all_v=[];all_c=[];all_ids=[];all_f=[];offset=0
    for obj in sorted(set(ids.ravel())-{0}):
        if not any(key[0]==obj for key in links):continue
        patch=binary_erosion(ids==obj,iterations=1)
        local_d=tabletop_depth(patch,d) if categories.get(obj)==60 else d
        result=tessellate(patch,local_d)
        if result is None:continue
        uv,f=result
        x,y=uv.T
        coords=camera_points(x,y,local_d[y,x],k)@cam[:3,:3].T+cam[:3,3]
        # Same-mask reprojection in another photo, not merely nearest pixels.
        tri=coords[f]
        sample=np.concatenate((tri,tri.mean(1)[:,None]),axis=1).reshape(-1,3)
        supported=np.zeros(len(f),bool);blocked=np.zeros(len(f),bool)
        for j, other in enumerate(poses):
            linked=links.get((obj,j))
            if not linked:continue
            ix,p,zz=project(sample,other,k,(h,w))
            u,v=p.T
            near=depths[j][v,u]
            agrees=(labels[j][v,u]==linked)
            absent=~np.isfinite(near)
            expected=abs(near-zz)<.027*zz
            good=np.zeros(len(sample),bool)
            good[ix]=agrees&(absent|expected)
            support=good.reshape(-1,4)
            supported|=support.all(1)
            # Do not put a foreground sheet in front of stable geometry.
            veto=np.zeros(len(sample),bool)
            veto[ix]=np.isfinite(near)&(zz<.96*near)
            blocked|=veto.reshape(-1,4).any(1)
        f=f[supported&~blocked]
        if not len(f):continue
        used,new_ids=np.unique(f,return_inverse=True)
        all_v.append(coords[used])
        all_c.append(rgb[y[used],x[used]])
        all_ids.append(np.full(len(used),obj,np.uint8))
        all_f.append(new_ids.reshape(-1,3)+offset);offset+=len(used)
    if not all_v:raise RuntimeError("No mask-consistent triangles found")
    return tuple(np.concatenate(a) for a in (all_v,all_c,all_ids,all_f))


def sample_mesh(points,colors,tris):
    # Dense first-surface approximation for CPU evaluation only.
    a,b,c=points[tris].transpose(1,0,2);ca,cb,cc=colors[tris].astype(float).transpose(1,0,2)
    pos=[];col=[]
    # Samples at triangle edges and interior; browser uses real triangles.
    for i in range(9):
        for j in range(9-i):
            u,v=i/8,j/8
            pos.append(a*(1-u-v)+b*u+c*v)
            col.append(ca*(1-u-v)+cb*u+cc*v)
    return np.concatenate(pos),np.rint(np.concatenate(col)).astype(np.uint8)


def mesh_scene(points,rgb,poses,k,model):
    """Generic entry: common calibration and an RGB-only reconstructed cloud."""
    if not 2<=len(rgb)<=5 or len(poses)!=len(rgb):
        raise ValueError("Provide two to five corresponding calibrated RGB views and poses")
    if any(im.shape!=rgb[0].shape for im in rgb):
        raise ValueError("This prototype assumes a common calibrated image size")
    result=[masks(photo,model) for photo in rgb]
    dets=[a[1] for a in result];labels=[a[0] for a in result]
    anchor=len(poses)//2
    d=[render_depth(points,cam,k,rgb[i].shape[:2]) for i,cam in enumerate(poses)]
    links0=owner_links(labels,d,poses,k,anchor)
    # Match category as well as reciprocal geometric ownership for all linked masks.
    links={key:o for key,o in links0.items()
           if dets[anchor][key[0]-1]["category"]==dets[key[1]][o-1]["category"]}
    categories={a["id"]:a["category"] for a in dets[anchor]}
    mapped=[np.zeros_like(a) for a in labels]
    mapped[anchor]=labels[anchor]
    for (stable,j),local in links.items():
        mapped[j][labels[j]==local]=stable
    seen=[set(a.ravel())-{0} for a in mapped]
    patch=[]; vertex_offset=0
    for i in range(len(poses)):
        current_links={(ob,j):ob for j,objects in enumerate(seen) if i!=j for ob in objects}
        try:
            v,col,oid,faces=build_mesh(rgb,d,mapped,poses,k,i,current_links,categories)
        except RuntimeError:
            continue
        patch.append((v,col,oid,faces+vertex_offset,np.full(len(faces),i,np.uint8)))
        vertex_offset+=len(v)
    if patch:
        xyz,tex,owner,tri,source=map(np.concatenate,zip(*patch))
    else:
        xyz=np.empty((0,3));tex=np.empty((0,3),np.uint8)
        owner=np.empty(0,np.uint8);tri=np.empty((0,3),np.int64);source=np.empty(0,np.uint8)
    return (xyz,tex,owner,tri,source),labels,dets,links,anchor


def main():
    import onnxruntime as ort
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","raw","baseline","shadow","auto","out"):p.add_argument(key,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True)
    with np.load(a.baseline/"geometry.npz") as f,np.load(a.shadow) as sh,np.load(a.auto) as au:
        points=np.concatenate((f["points"],f["fill"],sh["points"],au["points"]))
        colors=np.concatenate((f["colors"],f["fill_colors"],sh["colors"],au["colors"]))
        poses,k,names=(f[q] for q in ("poses","intrinsics","image_names"))
    rgb=[np.array(Image.open(a.baseline/"input_rgb"/n).convert("RGB")) for n in names]
    opt=ort.SessionOptions();opt.intra_op_num_threads=2
    model=ort.InferenceSession(str(a.model),sess_options=opt,providers=["CPUExecutionProvider"])
    (xyz,tex,owner,tri,source),labels,dets,links,anchor=mesh_scene(points,rgb,poses,k,model)
    if not len(tri):raise RuntimeError("No connected objects accepted in room fixture")
    np.savez_compressed(a.out/"objects.npz",points=xyz,colors=tex,owner=owner,triangles=tri,
                        source=source)
    np.savez_compressed(a.out/"segmented-inputs.npz",labels=labels)
    # Withheld frame and reference are opened only after the mesh has been saved.
    recon=c.Reconstruction(a.raw)
    original_poses=np.stack([camera_pose(recon.find_image_with_name(n)) for n in names])
    s,r,t,_=fit_similarity(poses[:,:3,3],original_poses[:,:3,3])
    im=recon.find_image_with_name(name(4671)); cam=camera_pose(im)
    target=np.array(Image.open(a.raw/name(4671)).convert("RGB"))
    h,w=target.shape[:2]
    ref=render_depth(np.array([recon.points3D[v.point3D_id].xyz for v in im.points2D
                               if v.has_point3D()]),cam,k,(h,w))
    dense,dc=sample_mesh(xyz,tex,tri)
    base,zb=paint(points@r.T*s+t,colors,cam,k,(h,w))
    layer,zl=paint(dense@r.T*s+t,dc,cam,k,(h,w))
    z0,z1=(minimum_filter(q,size=3,mode="constant",cval=np.inf) for q in (zb,zl))
    fill=~np.isfinite(z0)&np.isfinite(z1)
    final=np.where(fill[:,:,None],splat_rgb(layer,zl),splat_rgb(base,zb))
    _,before=accuracy(z0,ref);_,after=accuracy(np.where(fill,z1,z0),ref)
    anno=rgb[anchor].copy()
    for ob in dets[anchor]:
        area=labels[anchor]==ob["id"]
        if np.any(owner==ob["id"]):
            anno[area]=(.55*anno[area]+.45*PALETTE[(ob["id"]-1)%len(PALETTE)]).astype(np.uint8)
    outline=Image.fromarray(anno);dd=ImageDraw.Draw(outline)
    font=ImageFont.truetype("DejaVuSans.ttf",16)
    for ob in dets[anchor]:
        idx=ob["id"]
        if idx not in owner:continue
        yy,xx=np.where(labels[anchor]==idx)
        dd.text((int(np.median(xx)),int(np.median(yy))),ob["label"],font=font,fill="white",
                stroke_width=1,stroke_fill="black")
    report=dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                anchor=names[anchor],input_instances=dets,
                links=[dict(anchor_id=int(j),input_view=int(i),matched_instance=k0) for (j,i),k0 in links.items()],
                mesh_instances=[dict(**dets[anchor][int(j)-1],triangles=int((owner[tri[:,0]]==j).sum()))
                                for j in np.unique(owner)],
                triangles=len(tri),vertices=len(xyz),faces_by_input=np.bincount(source,minlength=len(poses)).tolist(),new_holdout_pixels=int(fill.sum()),
                baseline_correct_sparse=int(before.sum()),mesh_correct_sparse=int(after.sum()),
                reference_locations=int(np.isfinite(ref).sum()))
    card=Image.new("RGB",(1390,1064),(13,18,24));draw=ImageDraw.Draw(card)
    big=ImageFont.truetype("DejaVuSans.ttf",34);mid=ImageFont.truetype("DejaVuSans.ttf",22)
    draw.text((18,14),"Living room · connected objects, no blur",font=big,fill="white")
    draw.text((18,62),"Only matching instance masks and nearby 3D samples can create triangles.",font=mid,fill=(181,206,220))
    for i,(label,raster) in enumerate((
        ("Detected object boundaries",outline),("Actual withheld photo",Image.fromarray(target)),
        ("Dots only",Image.fromarray(splat_rgb(base,zb))),("Dots + object surfaces",Image.fromarray(final)))):
        x=16+690*(i%2);y=112+468*(i//2)
        draw.text((x,y),label,font=mid,fill="white")
        raster.thumbnail((673,424),Image.Resampling.LANCZOS);card.paste(raster,(x,y+30))
    card.save(a.out/"Living room - connected objects.png")
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
