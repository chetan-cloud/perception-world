"""Bounded SAM 2.1 Tiny tracking for point-prompted Colab experiments."""
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from PIL import Image

CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"


def validate_points(points):
    if not isinstance(points, (list, tuple)) or not 1 <= len(points) <= 4:
        raise ValueError("Provide 1–4 [x, y] positive points, one per object")
    data = np.asarray(points, dtype=float)
    if data.shape != (len(points), 2) or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Points must be finite nonnegative pixel coordinates")
    return data


def sam2_outputs(images, points, checkpoint):
    coords = validate_points(points)
    try:
        import torch
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        raise RuntimeError("Install the optional SAM 2 package; see notebooks/capture_colab.ipynb") from exc
    paths = sorted(Path(images).glob('*.jpg'))
    with Image.open(paths[0]) as first:
        if (coords[:, 0] >= first.width).any() or (coords[:, 1] >= first.height).any():
            raise ValueError("Points must lie inside the first prepared image")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else nullcontext()
    predictor, state = None, None
    try:
        with torch.inference_mode(), amp:
            predictor = build_sam2_video_predictor(CONFIG, str(checkpoint), device=device, apply_postprocessing=False)
            state = predictor.init_state(video_path=str(images), offload_video_to_cpu=True, offload_state_to_cpu=True)
            for object_id, point in enumerate(coords, start=1):
                predictor.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=object_id,
                    points=point[None].astype(np.float32), labels=np.array([1], dtype=np.int32))
            for index, ids, logits in predictor.propagate_in_video(state):
                masks = (logits > 0).detach().cpu().numpy()
                yield index, {"out_obj_ids": ids, "out_binary_masks": masks,
                              "out_probs": [None] * len(ids)}
    finally:
        if predictor is not None and state is not None:
            predictor.reset_state(state)
        del state, predictor
        if device == "cuda":
            torch.cuda.empty_cache()
