"""Compare an MCAP mirror against the original TUM ground-truth and depth files."""
import argparse
import io
import json
import tarfile
import numpy as np
from PIL import Image
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation


def _epoch(message):
    return message.timestamp.seconds + message.timestamp.nanos * 1e-9


def _member(index, suffix):
    parts = [m for m in index if m.name.endswith(suffix)]
    if len(parts) != 1:
        raise ValueError(f"Expected an unambiguous archive member: {suffix}")
    return parts[0]


def compare(mcap, trajectory_file, archive_file=None, *, limit=40):
    truth = np.loadtxt(trajectory_file)
    if truth.ndim != 2 or truth.shape[1] != 8 or limit < 1:
        raise ValueError("Expected a TUM 8-column trajectory and a positive limit")
    selected_poses, selected_depths = [], []
    with open(mcap, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, _, m in r.iter_decoded_messages(topics=["/ground-truth", "/depth"]):
            if channel.topic == "/ground-truth" and len(selected_poses) < limit:
                p,q=m.pose.position,m.pose.orientation
                selected_poses.append((_epoch(m),[p.x,p.y,p.z],[q.x,q.y,q.z,q.w]))
            elif channel.topic == "/depth" and len(selected_depths) < limit:
                selected_depths.append((_epoch(m),bytes(m.data)))
            if len(selected_poses) >= limit and len(selected_depths) >= limit:
                break
    if not selected_poses:
        raise ValueError("No mirrored poses")
    differences=[]
    for timestamp,pos,quat in selected_poses:
        original=truth[np.abs(truth[:,0]-timestamp).argmin()]
        dr=Rotation.from_quat(quat).inv()*Rotation.from_quat(original[4:8])
        differences.append((abs(timestamp-original[0]),float(np.linalg.norm(pos-original[1:4])),
                            float(np.degrees(dr.magnitude()))))
    report=dict(poses=len(differences),max_timestamp_difference_s=max(x[0] for x in differences),
                max_position_difference_m=max(x[1] for x in differences),
                max_orientation_difference_deg=max(x[2] for x in differences))
    if archive_file is not None:
        if not selected_depths:
            raise ValueError("No mirrored depth frames")
        with tarfile.open(archive_file,"r:*") as arc:
            members = [m for m in arc.getmembers() if m.isfile()]
            stem="/depth.txt"
            depth_index=[]
            for line in arc.extractfile(_member(members,stem)).read().decode().splitlines():
                if line.strip() and not line.startswith("#"):
                    t,path=line.split()[:2]
                    depth_index.append((float(t),"/"+path))
            original_times=np.array([x[0] for x in depth_index])
            matches=[]
            queued=[]
            for t,png in selected_depths:
                i=int(np.argmin(np.abs(original_times-t)))
                dt=abs(float(original_times[i])-t)
                # Reject a nearest-neighbor match that is not the same frame.
                if dt > .001:
                    matches.append((dt,False,False))
                    continue
                queued.append((_member(members,depth_index[i][1]), dt, png))
            # Read in archive order: avoid seeking backwards repeatedly in gzip.
            for member,dt,png in sorted(queued,key=lambda item:item[0].offset_data):
                actual=arc.extractfile(member).read()
                same_values=np.array_equal(np.asarray(Image.open(io.BytesIO(actual))),
                                           np.asarray(Image.open(io.BytesIO(png))))
                matches.append((dt,actual==png,bool(same_values)))
        report.update(depth_frames=len(matches),max_depth_timestamp_difference_s=max(x[0] for x in matches),
                      identical_png_bytes=sum(x[1] for x in matches),identical_depth_arrays=sum(x[2] for x in matches))
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mcap")
    p.add_argument("trajectory")
    p.add_argument("--archive")
    p.add_argument("--limit",type=int,default=40)
    args=p.parse_args()
    print(json.dumps(compare(args.mcap,args.trajectory,args.archive,limit=args.limit),indent=2))
