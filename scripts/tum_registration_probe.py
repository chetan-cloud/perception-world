"""Try stronger feature extraction on low-overlap RGB captures; score poses afterward."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from perception.reconstruction.benchmark import TUM_FR3_K,fit_similarity
from scripts.mipnerf_room_bench import camera_pose
from scripts.whole_rgb_baseline import dense_reconstruct


def register(root,stage,strategy):
    import pycolmap as c
    stage.mkdir(parents=True)
    inp=stage/"input_rgb";inp.mkdir();maps=stage/"maps";maps.mkdir()
    db=stage/"sfm.db"
    enlarged=strategy=="clahe"
    k=TUM_FR3_K.copy()
    if enlarged:
        k[:2]*=2.;k[:2,2]+=.5
    params=",".join(str(x) for x in (k[0,0],k[1,1],k[0,2],k[1,2]))
    for file in sorted((root/"input_rgb").glob("*.png")):
        img=cv2.imread(str(file),cv2.IMREAD_COLOR)
        if enlarged:
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            gray=cv2.createCLAHE(clipLimit=3.,tileGridSize=(8,8)).apply(gray)
            img=cv2.resize(gray,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(inp/file.name),img)
    c.extract_features(db,inp,camera_mode=c.CameraMode.SINGLE,
       reader_options=c.ImageReaderOptions(camera_model="PINHOLE",camera_params=params),
       extraction_options=c.FeatureExtractionOptions(num_threads=4),device=c.Device.cpu)
    c.match_exhaustive(db,matching_options=c.FeatureMatchingOptions(num_threads=4),device=c.Device.cpu)
    options=c.IncrementalPipelineOptions(num_threads=4,min_model_size=3,random_seed=7,
              ba_refine_focal_length=False,ba_refine_extra_params=False)
    options.min_num_matches=15
    options.mapper.init_min_num_inliers=36
    options.mapper.init_min_tri_angle=1.5
    reconstruction=c.incremental_mapping(db,inp,maps,options=options)
    if not reconstruction:return None
    model=max(reconstruction.values(),key=lambda r:r.num_reg_images())
    rr=sorted((im.name,camera_pose(im)) for im in model.images.values() if im.has_pose)
    if len(rr)<4:return None
    names,poses=zip(*rr)
    points=np.array([q.xyz for q in model.points3D.values()])
    return names,np.stack(poses),points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True)
    reports={}
    fits={}
    for mode in ["raw-relaxed","clahe"]:
        try:res=register(a.fixture,a.out/mode,mode)
        except Exception as exc:reports[mode]={"error":str(exc)};continue
        if res is None:
            reports[mode]={"status":"fewer than four registered views"}
            continue
        names,poses,p=res
        fits[mode]=(names,poses,p)
        # Build candidate geometry before inspection of the measured cameras.
        photos=[np.array(Image.open(a.fixture/"input_rgb"/n).convert("RGB")) for n in names]
        down=[np.array(Image.fromarray(x).resize((320,240),Image.Resampling.LANCZOS)) for x in photos]
        k=TUM_FR3_K.copy();k[:2]*=.5;k[:2,2]-=.25
        z=(p-poses[0,:3,3])@poses[0,:3,2]
        try:
            bounds=np.percentile(z[z>0],[5,97])*[.78,1.27]
            cloud,c,_=dense_reconstruct(down,poses,k,bounds,source_rgb=photos)
            np.savez_compressed(a.out/mode/"reconstruction.npz",points=cloud,colors=c,
                                camera_to_world=poses,image_names=names)
            reports[mode]={"registered":len(names),"sparse":len(p),"dense":len(cloud)}
        except Exception as exc:reports[mode]={"registered":len(names),"sparse":len(p),"dense_error":str(exc)}
    with np.load(a.fixture/"measured.npz") as f: actual=f["input_c2w"]
    for mode,(names,poses,_) in fits.items():
        ref=actual[[int(Path(n).stem) for n in names]]
        try:s,r,t,res=fit_similarity(poses[:,:3,3],ref[:,:3,3])
        except ValueError as e:
            reports[mode]["alignment_failed"]=str(e);continue
        angles=np.rad2deg(np.arccos(np.clip((np.trace((r@poses[:,:3,:3])@ref[:,:3,:3].transpose(0,2,1),
                                                    axis1=1,axis2=2)-1)*.5,-1,1)))
        reports[mode].update(metric_center_median_m=float(np.median(res)),metric_center_max_m=float(np.max(res)),
                             rotation_median_deg=float(np.median(angles)))
    (a.out/"report.json").write_text(json.dumps(reports,indent=2)+"\n")
    print(json.dumps(reports,indent=2))


if __name__=="__main__":main()
