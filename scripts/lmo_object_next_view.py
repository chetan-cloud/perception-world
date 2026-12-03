"""Compare pose-only per-object capture suggestions on measured LM-O data."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from perception.reconstruction.benchmark import camera_points
from perception.reconstruction.object_coverage import _project
from perception.reconstruction.object_fusion import cloud_from_labeled_geometry
from perception.reconstruction.object_next_view import rank_angles
from scripts.lmo_object_fusion import ANCHOR_OBJECT, SCENE

GROUPS=((58,(61,438)),(126,(549,691)))
TARGETS=(8,10)


def replay(archive):
    cases=[]
    with ZipFile(archive) as z:
        def image(p):
            with Image.open(BytesIO(z.read(f"{SCENE}/{p}.png"))) as im:
                return np.asarray(im)

        cams,gt=(json.loads(z.read(f"{SCENE}/{p}.json"))
                 for p in ("scene_camera","scene_gt"))
        poses={}
        for key,c in cams.items():
            anchors=[g for g in gt[key] if g["obj_id"]==ANCHOR_OBJECT]
            if len(anchors)!=1:
                continue
            r=np.asarray(anchors[0]["cam_R_m2c"]).reshape(3,3)
            u,_,vt=np.linalg.svd(r)
            if np.linalg.det(u@vt)<=0 or np.max(abs(r@r.T-np.eye(3)))>.005:
                continue
            r=u@vt
            t=np.asarray(anchors[0]["cam_t_m2c"])/1000
            poses[int(key)]=(np.column_stack((r,t)),np.asarray(c["cam_K"]).reshape(3,3),-r.T@t)

        def observation(n,obj):
            depth=image(f"depth/{n:06d}").astype(float)*cams[str(n)]["depth_scale"]/1000
            match=[i for i,g in enumerate(gt[str(n)]) if g["obj_id"]==obj]
            mask=image(f"mask_visib/{n:06d}_{match[0]:06d}")>0 if len(match)==1 else np.zeros(depth.shape,bool)
            return depth,mask

        exclusions={j for i,hs in GROUPS for j in (i,*hs)}
        for seed,heldout in GROUPS:
            s_pose,s_k,camera=poses[seed]
            pool=[p for p in sorted(poses) if p not in exclusions
                  and .04<=np.linalg.norm(poses[p][2]-camera)<=.38]
            for obj in TARGETS:
                d,mask=observation(seed,obj)
                h,w=d.shape
                y,x=np.mgrid[0:h:2,0:w:2]
                ok=d[y,x]>0
                xyz=(camera_points(x[ok],y[ok],d[y[ok],x[ok]],s_k)-s_pose[:,3])@s_pose[:,:3]
                # Keep all seed points in the z-buffer; shape normals are
                # needed only for the selected object's valid interior.
                labels=np.where(mask,obj,-1)[None]
                asset=dict(points=xyz,source_view=np.zeros(len(xyz),int),depth=d[None],
                           world_to_camera=s_pose[None],intrinsics=s_k[None],
                           image_bounds=np.array([[0,0,w,h,w,h]]))
                seed_cloud=cloud_from_labeled_geometry(asset,labels,normal_method="plane")
                target_xyz=seed_cloud.xyz[seed_cloud.ids==obj]
                rank=rank_angles(seed_cloud.xyz,seed_cloud.ids,seed_cloud.normals,obj,[camera],
                                 [(poses[p][0],poses[p][1],d.shape) for p in pool])
                eligible=[r for r in rank if r["angle_deg"]>=15.]
                if not eligible or not any(r["score"]>0 for r in eligible):
                    cases.append(dict(seed=seed,object=obj,error="No useful candidate poses"))
                    continue
                choices=dict(sweep=eligible[0],angle_novelty=max(eligible,key=lambda r:r["angle_deg"]),
                             object_aware=max(eligible,key=lambda r:r["score"]))
                # Only after selecting all arms do we load candidate imagery.
                tree=cKDTree(target_xyz)
                additions={}
                for name,row in choices.items():
                    n=pool[row["candidate"]]
                    depth,m=observation(n,obj)
                    pose,k,_=poses[n]
                    yy,xx=np.where(m&(depth>0))
                    points=(camera_points(xx,yy,depth[yy,xx],k)-pose[:,3])@pose[:,:3]
                    additions[name]=points[tree.query(points)[0]>=.007]
                    row.update(frame=n,measured_object_pixels=len(xx),novel_candidates=len(additions[name]))
                budget=min(300,*(len(p) for p in additions.values()))
                tests=[(n,*observation(n,obj)) for n in heldout]
                measure=sum(int((m&(d>0)).sum()) for _,d,m in tests)

                def correct(cloud,others,others_ids):
                    good=[]
                    cloud=np.concatenate((others,cloud))
                    ids=np.concatenate((others_ids,np.full(len(cloud)-len(others),obj)))
                    for n,d,m in tests:
                        pose,k,_=poses[n]
                        z,owner=_project(cloud,ids,pose,k,d.shape,0)
                        good.append((m&(d>0)&(owner==obj)&(abs(z-d)<=.025)).ravel())
                    return np.concatenate(good)

                keep=seed_cloud.ids!=obj
                other=seed_cloud.xyz[keep]
                other_ids=seed_cloud.ids[keep]
                base=correct(target_xyz,other,other_ids)
                for name,a in additions.items():
                    out=[]
                    for r in (11,29,47):
                        indices=np.random.default_rng(r).choice(len(a),budget,replace=False)
                        end=correct(np.concatenate((target_xyz,a[indices])),other,other_ids)
                        out.append(dict(gained=int(sum(end&~base)),lost=int(sum(base&~end))))
                    choices[name]["outcomes"]=out
                cases.append(dict(seed=seed,object=obj,heldouts=heldout,pooled_poses=len(pool),
                                  seed_object_points=len(target_xyz),added_budget=budget,
                                  measured_heldout_pixels=measure,seed_accurate=int(sum(base)),choices=choices))
    return cases


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(replay(p.parse_args().archive),indent=2))
