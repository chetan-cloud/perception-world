"""Replay two additive updates against a stable three-photo anchor."""
import argparse
import json
from pathlib import Path

import numpy as np

from perception.reconstruction.benchmark import TUM_FR3_K, fit_similarity, input_correspondences, render_depth
from perception.reconstruction.incremental import (
    compact_redundant_indices, conservative_merge, seed_pixel_layers,
)
from perception.reconstruction.visibility import NEAR_METERS
from scripts.three_seed_ablation import score_transitions


def fixed_clouds(seed, fourth, fifth, *, seed_layers=None, random_seed=11):
    """Trim seed points only; keep every accepted point from both updates."""
    if len(seed) - len(fourth) - len(fifth) < 1:
        raise ValueError("Fixed budget must retain at least one seed point")
    rng = np.random.default_rng(random_seed)
    ids = np.arange(len(seed))
    retained = []
    for adds in (fourth,fifth):
        n = len(ids)-len(adds)
        if seed_layers is None:
            keep = np.sort(rng.choice(len(ids),n,replace=False)) if n != len(ids) else np.arange(n)
        else:
            keep = compact_redundant_indices(seed[ids],n,seed_layers=[c[ids] for c in seed_layers])
        ids = ids[keep]
        retained.append(ids)
    i4,i5 = retained
    return np.concatenate((seed[i4],fourth)),np.concatenate((seed[i5],fourth,fifth))


def replay(root, *, fixed=False):
    root = Path(root)
    seed, four, five = (root/name for name in ("seed_only","sweep","fifth"))
    keys = ("input_depth_m","input_c2w","heldout_depth_m","heldout_c2w")
    with np.load(four/"measured.npz",allow_pickle=False) as a, np.load(five/"measured.npz",allow_pickle=False) as b:
        if not all(np.array_equal(a[k],b[k][:4] if k.startswith("input_") else b[k],equal_nan=True) for k in keys):
            raise ValueError("Measured frames changed across the update")
        depths, poses, truth, hp = (a[k] for k in keys)
    if truth.ndim == 2:
        truth,hp = truth[None],hp[None]
    near = np.linalg.norm(hp[:,None,:3,3]-poses[None,:3,:3,3],axis=-1).min(axis=1) <= NEAR_METERS
    for i in range(4):
        name = f"{i:02d}.png"
        arms = (seed,four,five) if i<3 else (four,five)
        if len({(a/"input_rgb"/name).read_bytes() for a in arms}) != 1:
            raise ValueError(f"Input RGB differs: {name}")
    f = json.loads((five/"frames.json").read_text())["frames"]
    previous = json.loads((four/"frames.json").read_text())["frames"]
    if (f[:4]+f[5:] != previous or len(f) != 5+len(truth) or
            [x["role"] for x in f[:5]] != ["input"]*5 or
            any(x["role"] != "heldout" for x in f[5:]) or
            len({x["rgb_index"] for x in f}) != len(f)):
        raise ValueError("Expected five distinct inputs and independent holdouts")
    view_keys = ("depth","confidence","world_to_camera","intrinsics","image_bounds")

    def align(model):
        x,y = input_correspondences({k:model[k][:3] for k in view_keys},depths[:3],poses[:3])
        return fit_similarity(x,y)

    def project(points, fit):
        scale,rot,trans = fit[:3]
        scene = points @ rot.T * scale + trans
        return np.stack([render_depth(scene,p,TUM_FR3_K,z.shape) for p,z in zip(hp,truth)])

    def summary(base, merge, rebuild):
        rows = score_transitions(dict(seed_only=base,gap=merge,sweep=rebuild),truth,near)
        for row in rows.values():
            m = row["models"]
            m["reference"],m["incremental"],m["full_rerun"] = (
                m.pop("seed_only"),m.pop("gap"),m.pop("sweep"))
        return rows

    def geometry(arm):
        return np.load(arm/"reconstruction/geometry.npz",allow_pickle=False)

    with geometry(seed) as b, geometry(four) as e4, geometry(five) as e5:
        if [len(x["depth"]) for x in (b,e4,e5)] != [3,4,5]:
            raise ValueError("Expected three, four and five-photo geometry")
        first, d4 = conservative_merge(b,e4)
        second, d5 = conservative_merge({**{k:b[k] for k in view_keys},"points":first},e5)
        for prev,next_ in ((b["points"],first),(first,second)):
            if not np.array_equal(prev,next_[:len(prev)]):
                raise ValueError("Incremental update changed earlier points")
        seed_fit = align(b)
        orig = project(b["points"],seed_fit)
        r4,r5 = (project(x["points"],align(x)) for x in (e4,e5))
        if fixed:
            original = b["points"]
            if any(len(m["points"]) != 100000 for m in (b,e4,e5)):
                raise ValueError("Fixed replay requires 100,000-point seed and full rebuilds")
            add4,add5 = first[len(original):],second[len(first):]

            def run(**kw):
                c4,c5 = fixed_clouds(original,add4,add5,**kw)
                if len(c4) != len(c5) or len(c4) != 100000:
                    raise ValueError("Fixed point budget was not met")
                s4,s5 = (project(c,seed_fit) for c in (c4,c5))
                return dict(first_vs_seed=summary(orig,s4,r4),
                            second_vs_seed=summary(orig,s5,r5),
                            second_vs_prior_incremental=summary(s4,s5,r5))

            return dict(point_budget=100000, accepted_update_points=[len(add4),len(add5)],
                        random={s:run(random_seed=s) for s in (11,29,47)},
                        projection_aware=run(seed_layers=seed_pixel_layers(b)))
        p4,p5 = (project(x,seed_fit) for x in (first,second))
        return dict(point_budget="native (not matched)",
                    point_counts=dict(seed=len(b["points"]),incremental4=len(first),
                                      incremental5=len(second),rebuild4=len(e4["points"]),
                                      rebuild5=len(e5["points"])),
                    first_merge=d4,second_merge=d5,
                    first_vs_seed=summary(orig,p4,r4),
                    second_vs_seed=summary(orig,p5,r5),
                    second_vs_prior_incremental=summary(p4,p5,r5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--fixed",action="store_true",help="Replay both updates at 100,000 points")
    a = p.parse_args()
    print(json.dumps(replay(a.root,fixed=a.fixed),indent=2))
