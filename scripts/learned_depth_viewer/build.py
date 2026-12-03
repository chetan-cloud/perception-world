import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

def enc(b):return base64.b64encode(b).decode("ascii")
root=Path(__file__).parent
with np.load(sys.argv[1]) as f, np.load(sys.argv[2]) as sh,np.load(sys.argv[3]) as au:
    poses=f["poses"];k=f["intrinsics"]
    p=np.concatenate((f["points"],f["fill"],sh["points"],au["points"]))
    c=np.concatenate((f["colors"],f["fill_colors"],sh["colors"],au["colors"])).astype("uint8")
wide_file,anchor_file=map(Path,sys.argv[5:7])
with np.load(wide_file) as f,np.load(anchor_file) as g:
    wide,wc,anchors,ac=f["points"],f["colors"],g["points"],g["colors"]
old_count=len(p)
p=np.concatenate((p,wide,anchors));c=np.concatenate((c,wc,ac))
camera=poses[2]
def local(pts):
    x=(pts-camera[:3,3])@camera[:3,:3];x[:,1]*=-1
    return x
path=Path(sys.argv[4])
with np.load(path) as g:
    mp=local(g["points"]);mc=g["colors"];tri=g["triangles"].copy()
    own=g["owner"];source=g["source"]
seen=set(own.tolist())
palette=np.array([[235,135,125],[114,205,226],[251,201,124],[136,222,164],
                  [201,168,239],[240,170,216],[224,226,113],[105,186,233]],np.uint8)
mask_color=palette[(own-1)%len(palette)]
camera_centers=local(poses[:,:3,3])
a,b,d=mp[tri].transpose(1,0,2)
back=(np.cross(b-a,d-a)*(a-camera_centers[source])).sum(1)>0
tri[back]=tri[back][:,[0,2,1]]
keys=own[tri[:,0]]
idx=np.argsort(keys,kind="stable")
tri,keys=tri[idx],keys[idx]
rep=json.loads((path.parent/"report.json").read_text())
meta_objs=[]
for obj in rep["mesh_instances"]:
    v=dict(obj);sel=np.flatnonzero(keys==obj["id"]);assert len(sel)>0
    v["offset"]=int(sel[0]*12);v["count"]=int(sel.size*3)
    meta_objs.append(v)
xyz=local(p)
lo=np.minimum(xyz.min(0),mp.min(0))
span=np.maximum(xyz.max(0),mp.max(0))-lo
q=lambda v:enc(np.rint((v-lo)/span*65535).astype("<u2").tobytes())
meta=dict(min=lo.tolist(),span=span.tolist(),pivot=float(np.median(xyz[:100000,2])),
          fovscale=float(2*k[1,1]/519),imageAspect=779/519,points=old_count,wide=len(wide),anchors=len(anchors),
          ntri=tri.size,objects=meta_objs)
img=Image.open(path.parent/"Living room - connected objects.png").crop((706,610,1344,1034)).convert("RGB")
b=io.BytesIO();img.save(b,format="JPEG",quality=87)
s=(root/"index.template.html").read_text()
for key,value in dict(META=json.dumps(meta),POSITIONS=q(xyz),COLORS=enc(c.tobytes()),MESH_POS=q(mp),
    MESH_RGB=enc(mc.tobytes()),MESH_IDS=enc(mask_color.tobytes()),MESH_TRI=enc(tri.astype("<u4").tobytes()),
    STILL="data:image/jpeg;base64,"+enc(b.getvalue())).items():
    s=s.replace('__'+key+'__',value)
Path(sys.argv[7]).write_text(s)
