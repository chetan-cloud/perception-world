"""Real-data smoke test for the display coverage gate, using supplied masks and poses."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from perception.reconstruction.benchmark import camera_points
from perception.reconstruction.object_coverage import assess
from scripts.lmo_object_fusion import ANCHOR_OBJECT, OTHER_INPUTS, SCENE


def replay(path):
    with ZipFile(path) as z:
        def image(p):
            with Image.open(BytesIO(z.read(f"{SCENE}/{p}.png"))) as im:
                return np.asarray(im)

        cams,gt=(json.loads(z.read(f"{SCENE}/{p}.json"))
                 for p in ("scene_camera","scene_gt"))
        views=[]
        for frame in OTHER_INPUTS:
            pose=gt[str(frame)]
            anchor,= [x for x in pose if x["obj_id"]==ANCHOR_OBJECT]
            r=np.asarray(anchor["cam_R_m2c"]).reshape(3,3)
            u,_,vt=np.linalg.svd(r)
            if np.linalg.det(u@vt)<=0 or np.max(abs(r@r.T-np.eye(3)))>.005:
                raise ValueError("Invalid benchmark rotation")
            r=u@vt
            t=np.asarray(anchor["cam_t_m2c"])/1000
            depth=image(f"depth/{frame:06d}").astype(float)*cams[str(frame)]["depth_scale"]/1000
            k=np.asarray(cams[str(frame)]["cam_K"]).reshape(3,3)
            labels=np.full(depth.shape,-1)
            overlap=np.zeros(depth.shape,bool)
            for j,obj in enumerate(pose):
                mask=image(f"mask_visib/{frame:06d}_{j:06d}")>0
                overlap|=mask&(labels>0)
                labels[mask]=obj["obj_id"]
            labels[overlap]=-1
            views.append((np.column_stack((r,t)),k,depth,labels))

    # Dense seed for the selected object; background/occluders remain sampled
    # separately at 4 px. Evaluation frames do not add geometry to this seed.
    w2c,k,depth,labels=views[0]
    yy,xx=np.indices(depth.shape)
    keep=(depth>0)&((labels==10)|((yy%4==0)&(xx%4==0)))
    xyz=(camera_points(xx[keep],yy[keep],depth[keep],k)-w2c[:,3])@w2c[:,:3]
    ids=labels[keep]
    single=assess(xyz,ids,[views[0],views[0]])[10]
    reappears=assess(xyz,ids,views)[10]
    return dict(frames=OTHER_INPUTS,cloud_points=len(ids),object_points=int((ids==10).sum()),
                single_view_repeated=single,hidden_then_reappears=reappears)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(replay(p.parse_args().archive),indent=2))
