"""Export an offline interactive viewer for a labeled point cloud."""
import argparse
from importlib.resources import files
import json
from pathlib import Path

import numpy as np

from .uncertain_preview import PreviewEvidence


def export_viewer(points, ids, colors, evidence, output):
    points,ids,colors=map(np.asarray,(points,ids,colors))
    if (points.ndim!=2 or points.shape[1]!=3 or not 0<len(points)<=100000
            or not np.isfinite(points).all() or ids.shape!=(len(points),)
            or not np.issubdtype(ids.dtype,np.integer) or (ids< -1).any()
            or (ids>2**31-1).any() or colors.shape!=points.shape or colors.dtype!=np.uint8
            or any(type(i) is not int or i<=0 or not isinstance(v,PreviewEvidence)
                   for i,v in evidence.items())):
        raise ValueError("Expected a labeled, finite cloud with uint8 RGB and valid evidence")
    xyz=points.astype(float)
    min_,max_=xyz.min(axis=0),xyz.max(axis=0)
    xyz-= (min_+max_)*.5
    xyz/=max(1e-6,float(np.max(np.linalg.norm(xyz,axis=1)))*2)
    payload=json.dumps(dict(points=np.round(xyz,6).tolist(),ids=ids.tolist(),rgb=colors.tolist(),
                            evidence={i:vars(v) for i,v in evidence.items()}),
                       separators=(",",":"),allow_nan=False)
    js=files(__package__).joinpath("object_viewer.js").read_text(encoding="utf-8")
    html="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Object-aware scene viewer</title>
<style>
body{margin:0;background:#101723;color:#ebf3ff;font:16px system-ui;padding:24px 14px}
main{max-width:740px;margin:auto}h1{font-size:1.45rem;margin:0 0 6px}
p{color:#bdc9d9;margin:8px 0 14px} canvas{display:block;width:100%;height:auto;touch-action:none;
border:1px solid #4c607a;border-radius:14px;cursor:grab;box-sizing:border-box}
nav{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}button{font:inherit;padding:9px 13px;
background:#213149;color:#f0f5ff;border:1px solid #637f9f;border-radius:8px}
</style>
<main><h1>Object-aware scene viewer</h1><p>Drag or use the arrow keys to orbit. Unresolved objects appear blurred.</p>
<canvas id="viewport" width="520" height="360" tabindex="0" aria-label="Interactive labeled point cloud"></canvas>
<nav aria-label="View controls"><button id="zoom-in">Zoom in</button><button id="zoom-out">Zoom out</button><button id="reset">Reset view</button></nav>
<p id="scene-status" aria-live="polite"></p></main>
<script type="application/json" id="scene-data">"""+payload+"""</script>
<script>"""+js+"""</script></html>"""
    with Path(output).open("x",encoding="utf-8") as f:
        f.write(html)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cloud",type=Path,help="ObjectCloud NPZ with xyz and ids arrays")
    p.add_argument("colors",type=Path,help="One uint8 RGB row per cloud point (.npy)")
    p.add_argument("output",type=Path,help="New HTML file")
    p.add_argument("--evidence",type=Path)
    a=p.parse_args()
    e=json.loads(a.evidence.read_text()) if a.evidence else {}
    with np.load(a.cloud,allow_pickle=False) as c:
        export_viewer(c["xyz"],c["ids"],np.load(a.colors,allow_pickle=False),
                      {int(i):PreviewEvidence(**v) for i,v in e.items()},a.output)


if __name__=="__main__":
    main()
