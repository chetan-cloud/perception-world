from pathlib import Path
import json, io, sys, base64
import numpy as np
from PIL import Image

def encode(a):
    return base64.b64encode(a).decode("ascii")

base=Path(__file__).parent
fixture=Path(sys.argv[1])
with np.load(fixture/"geometry.npz",allow_pickle=False) as f:
    raw, fill, pose, k = [f[a] for a in ("points","fill","poses","intrinsics")]
    with np.load(sys.argv[2],allow_pickle=False) as additions:
        shadow, shadow_rgb=additions["points"],additions["colors"]
    with np.load(sys.argv[3],allow_pickle=False) as additions:
        auto, auto_rgb=additions["points"],additions["colors"]
    camera=pose[2]
    xyz=(np.concatenate((raw,fill,shadow,auto))-camera[:3,3]) @ camera[:3,:3]
    xyz[:,1]*=-1
    colors=np.concatenate((f["colors"],f["fill_colors"],shadow_rgb,auto_rgb)).astype("uint8")
    origin=xyz.min(0)
    span=xyz.max(0)-origin
    quantized=np.rint((xyz-origin)/span*65535).astype("<u2")
    assert np.isfinite(xyz).all() and max(span)/65535 < .001
    meta=dict(min=origin.tolist(),span=span.tolist(),pivot=float(np.median(xyz[:len(raw),2])),
              fovscale=float(2*k[1,1]/519),imageAspect=779/519,raw=len(raw),fill=len(fill),shadow=len(shadow),auto=len(auto))
input_image=np.array(Image.open(fixture/"input_rgb"/"DSCF4670.JPG").convert("RGB"))
meta["photoMean"]=np.round(input_image.mean(axis=(0,1)),2).tolist()
preview=Image.open(Path(sys.argv[3]).parent/"Living room - automatic dark fill.png")
preview=preview.crop((481,545,870,930)).convert("RGB")
b=io.BytesIO();preview.save(b,format="JPEG",quality=85)
template=(base/"continuous.template.html").read_text()
output=template.replace("__BLUR_FUNCTION__",(base.parent/"room_blur_backdrop.js").read_text()).replace("__META__",json.dumps(meta)).replace("__POSITIONS__",encode(quantized.tobytes())).replace("__COLORS__",encode(colors.tobytes())).replace("__STILL__","data:image/jpeg;base64,"+encode(b.getvalue()))
Path(sys.argv[4]).write_text(output)
print(meta)
