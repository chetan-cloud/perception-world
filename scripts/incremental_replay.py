"""CPU-only incremental merge replay using saved three-/four-photo geometry."""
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


def matched_indices(seed_count, full_counts, addition_counts, *, cap=100000,
                    max_reserved=5000, random_seed=11):
    """Allocate an identical deterministic seed reserve without reading test data."""
    if (seed_count < 1 or cap < 1 or max_reserved < 0 or not full_counts
            or len(full_counts) != len(addition_counts) or min(full_counts) < 1
            or min(addition_counts) < 0):
        raise ValueError("Invalid cloud counts or budget")
    budget = min(seed_count, min(full_counts), cap)
    reserved = min(max_reserved, min(addition_counts), budget-1)
    rng = np.random.default_rng(random_seed)

    def select(n, k):
        return np.arange(n) if n == k else np.sort(rng.choice(n,k,replace=False))

    shared = select(seed_count,budget-reserved)
    full = [select(n,budget) for n in full_counts]
    new = [select(n,reserved) for n in addition_counts]
    return shared, full, new, budget, reserved


def replay(root, *, matched=False, redundant=False, projected=False):
    root = Path(root)
    paths = {arm:root/arm/"reconstruction"/"geometry.npz" for arm in ("seed_only","gap","sweep")}
    params = ("input_depth_m","input_c2w","heldout_depth_m","heldout_c2w")
    with np.load(root/"gap/measured.npz", allow_pickle=False) as g, np.load(root/"sweep/measured.npz", allow_pickle=False) as s:
        if not all(np.array_equal(g[k][:3] if k.startswith("input") else g[k],
                                  s[k][:3] if k.startswith("input") else s[k], equal_nan=True) for k in params):
            raise ValueError("Expected the same measured seeds and holdouts")
        depths, poses, truth, hp = (g[k][:3] if k.startswith("input") else g[k] for k in params)
    for i in range(3):
        name = f"{i:02d}.png"
        if len({(root/arm/"input_rgb"/name).read_bytes() for arm in paths}) != 1:
            raise ValueError(f"Shared seed photos differ: {name}")
    if truth.ndim == 2:
        truth,hp = truth[None],hp[None]
    near = np.linalg.norm(hp[:,None,:3,3]-poses[None,:,:3,3],axis=-1).min(axis=1) <= NEAR_METERS

    def align(model):
        keys = ("depth","confidence","world_to_camera","intrinsics","image_bounds")
        x,y = input_correspondences({k:model[k][:3] for k in keys},depths,poses)
        return fit_similarity(x,y)[:3]

    def project(points, alignment):
        scale,rot,trans = alignment
        aligned = points @ rot.T * scale + trans
        return np.stack([render_depth(aligned,p,TUM_FR3_K,z.shape) for p,z in zip(hp,truth)])

    def summarize(baseline, merge, rebuild):
        rows = score_transitions(dict(seed_only=baseline,gap=merge,sweep=rebuild),truth,near)
        for row in rows.values():
            m = row["models"]
            m["incremental"],m["full_rerun"] = m.pop("gap"),m.pop("sweep")
        return rows

    report, clouds = {}, {}
    with np.load(paths["seed_only"], allow_pickle=False) as base:
        base_fit = align(base)
        seed_projection = project(base["points"],base_fit)
        for arm in ("gap","sweep"):
            with np.load(paths[arm], allow_pickle=False) as extended:
                merged, diagnostics = conservative_merge(base,extended)
                full, full_fit = extended["points"], align(extended)
            clouds[arm] = (merged[len(base["points"]):],full,full_fit)
            report[arm] = dict(merge=diagnostics,scores=summarize(
                seed_projection,project(merged,base_fit),project(full,full_fit)))
        if matched or redundant or projected:
            original = base["points"]
            draws = []
            variants = {}
            if redundant:
                variants["redundancy_aware_budget"] = None
            if projected:
                variants["projection_aware_budget"] = seed_pixel_layers(base)
            variant_draws = {name:[] for name in variants}
            retained_geometry = {}
            for seed in (11,29,47):
                keeps, full_ids, add_ids, budget, reserved = matched_indices(
                    len(original),[len(c[1]) for c in clouds.values()],
                    [len(c[0]) for c in clouds.values()],random_seed=seed)
                shared = original[keeps]
                shared_projection = project(shared,base_fit)
                for name, layer in variants.items():
                    if name not in retained_geometry:
                        idx = compact_redundant_indices(original,len(keeps),seed_layers=layer)
                        retained = original[idx]
                        retained_geometry[name] = retained, project(retained,base_fit)
                by_arm = {}
                variant_arms = {name:{} for name in variants}
                for i, (arm,(adds,full,full_fit)) in enumerate(clouds.items()):
                    additions = adds[add_ids[i]]
                    inc = project(np.concatenate((shared,additions)),base_fit)
                    rebuilt = project(full[full_ids[i]],full_fit)
                    by_arm[arm] = dict(vs_original=summarize(seed_projection,inc,rebuilt),
                                      vs_shared_subset=summarize(shared_projection,inc,rebuilt))
                    for name, (retained,retained_projection) in retained_geometry.items():
                        dense_inc = project(np.concatenate((retained,additions)),base_fit)
                        variant_arms[name][arm] = dict(
                            vs_original=summarize(seed_projection,dense_inc,rebuilt),
                            vs_shared_subset=summarize(retained_projection,dense_inc,rebuilt))
                draws.append(dict(seed=seed,budget=budget,reserved=reserved,arms=by_arm))
                for name, arms in variant_arms.items():
                    variant_draws[name].append(dict(seed=seed,budget=budget,reserved=reserved,arms=arms))
            report["matched_budget"] = draws
            report.update(variant_draws)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--matched",action="store_true",help="Replay three fixed matched-budget subsets")
    p.add_argument("--redundant",action="store_true",
                   help="Also compare geometry-aware eviction with the same additions")
    p.add_argument("--projected",action="store_true",
                   help="Also compare eviction that first protects seed pixel-depth occupancy")
    a = p.parse_args()
    print(json.dumps(replay(a.root, matched=a.matched, redundant=a.redundant,
                            projected=a.projected),indent=2))
