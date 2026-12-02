"""Prepare three input RGBs and independent measured-depth tests from Voxel51's TUM MCAP."""
import argparse
import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation


def seconds(msg):
    return msg.timestamp.seconds + msg.timestamp.nanos * 1e-9


def prepare(source, output):
    output.mkdir()
    rgb = []
    dep, poses = [], []
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp)/"sequence.h264"
        with open(source,"rb") as f, video.open("wb") as h264:
            reader=make_reader(f, decoder_factories=[DecoderFactory()])
            for _,channel,_,msg in reader.iter_decoded_messages(topics=["/rgb","/depth","/ground-truth"]):
                t=seconds(msg)
                if channel.topic == "/rgb":
                    rgb.append(t)
                    h264.write(msg.data)
                elif channel.topic == "/depth":
                    dep.append((t,bytes(msg.data)))
                else:
                    p=msg.pose.position
                    q=msg.pose.orientation
                    c2w=np.eye(4)
                    c2w[:3,:3] = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
                    c2w[:3,3] = [p.x,p.y,p.z]
                    poses.append((t,c2w))
        pict=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
            "frame=pict_type","-of","json",str(video)],text=True)
        frames=json.loads(pict)["frames"]
        if len(frames)!=len(rgb) or any(x["pict_type"]=="B" for x in frames):
            raise ValueError("Cannot safely match H.264 presentation order to MCAP RGB timestamps")
        ds=np.array([t for t,_ in dep]); ps=np.array([t for t,_ in poses])
        matches=[]
        for i,t in enumerate(rgb):
            di=int(np.argmin(abs(ds-t))); pi=int(np.argmin(abs(ps-t)))
            if abs(ds[di]-t)<=.025 and abs(ps[pi]-t)<=.020:
                matches.append((i,t,di,pi))
        if not matches:
            raise ValueError("No timestamp matches")
        fixed_offsets=[1., 2.5, 4., 3.25]
        chosen=[min(matches,key=lambda a: abs(a[1]-(rgb[0]+s))) for s in fixed_offsets]
        if len(set(x[0] for x in chosen))!=4 or len(set(x[2] for x in chosen))!=4:
            raise ValueError("Selected frames must have distinct RGB and depth samples")
        indices=sorted(x[0] for x in chosen)
        select="+".join(f"eq(n\\,{i})" for i in indices)
        subprocess.run(["ffmpeg","-v","error","-i",str(video),"-vf",f"select={select}",
                        "-fps_mode","vfr",str(Path(tmp)/"frame-%02d.png")],check=True)
        frames={i:Path(tmp)/f"frame-{k+1:02d}.png" for k,i in enumerate(indices)}
        photos=output/"input_rgb"; photos.mkdir()
        for k,(i,*_) in enumerate(chosen[:-1]):
            (photos/f"{k:02d}.png").write_bytes(frames[i].read_bytes())
        depth_images=[np.asarray(Image.open(io.BytesIO(dep[d][1])),np.float32)/5000 for _,_,d,_ in chosen]
        transforms=[poses[p][1] for *_,p in chosen]
        np.savez_compressed(output/"measured.npz", input_depth_m=depth_images[:-1],
            input_c2w=transforms[:-1], heldout_depth_m=depth_images[-1], heldout_c2w=transforms[-1])
        (output/"heldout_rgb.png").write_bytes(frames[chosen[-1][0]].read_bytes())
        (output/"frames.json").write_text(json.dumps({"sequence":"freiburg3_structure_texture_near",
            "source":"https://huggingface.co/datasets/Voxel51/TUM-RGBD",
            "frames":[dict(role="input" if k<3 else "heldout",rgb_index=i,rgb_time=t,
                           depth_offset_seconds=dep[d][0]-t,pose_offset_seconds=poses[p][0]-t)
                      for k,(i,t,d,p) in enumerate(chosen)]},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcap");parser.add_argument("output",type=Path)
    a=parser.parse_args();prepare(a.mcap,a.output)
