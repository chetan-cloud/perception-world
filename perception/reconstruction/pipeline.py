"""VGGT reconstruction, with explicit camera conventions and unknown metric scale."""
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image


def infer_vggt(paths, model_id):
    try:
        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images_square
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    except ImportError as exc:
        raise RuntimeError("Install VGGT and compatible PyTorch using the reconstruction notebook") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime before reconstruction; preparation works on CPU")
    model = images = prediction = None
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        model = VGGT.from_pretrained(model_id).eval().to('cuda')
        images, image_bounds = load_and_preprocess_images_square([str(p) for p in paths], target_size=518)
        images = images.to('cuda')
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
            prediction = model(images)
            extrinsics, intrinsics = pose_encoding_to_extri_intri(prediction['pose_enc'], images.shape[-2:])
        return {
            'depth': prediction['depth'][0, ..., 0].float().cpu().numpy(),
            'confidence': prediction['depth_conf'][0].float().cpu().numpy(),
            'world_to_camera': extrinsics[0].float().cpu().numpy(),
            'intrinsics': intrinsics[0].float().cpu().numpy(),
            'rgb': (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).clip(0,255).astype(np.uint8),
            'image_bounds': image_bounds.numpy(),
            'runtime': {'seconds_including_model_load': time.perf_counter()-start,
                        'peak_gpu_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                        'gpu': torch.cuda.get_device_name(0), 'precision': str(dtype)},
        }
    finally:
        del prediction, images, model
        torch.cuda.empty_cache()


def export_geometry(data, directory, *, confidence_percentile=30, max_points=100000):
    """Validate camera/depth predictions and export aligned colored world points."""
    depth = np.asarray(data['depth'], dtype=np.float32)
    conf = np.asarray(data['confidence'], dtype=np.float32)
    rgb = np.asarray(data['rgb'])
    cameras = np.asarray(data['world_to_camera'], dtype=np.float32)
    intrinsics = np.asarray(data['intrinsics'], dtype=np.float32)
    bounds = np.asarray(data['image_bounds'], dtype=np.float32)
    if depth.ndim != 3:
        raise ValueError('Expected depth shape [views, height, width]')
    n,h,w = depth.shape
    if conf.shape != depth.shape or rgb.shape != (n,h,w,3) or rgb.dtype != np.uint8:
        raise ValueError('Depth, confidence, and RGB grids must align')
    if cameras.shape != (n,3,4) or intrinsics.shape != (n,3,3) or bounds.shape != (n,6):
        raise ValueError('Invalid camera matrices or preprocessing bounds')
    if not np.isfinite(cameras).all() or not np.isfinite(intrinsics).all() or not np.isfinite(bounds).all():
        raise ValueError('Camera parameters must be finite')
    if (intrinsics[:, [0,1], [0,1]] <= 0).any():
        raise ValueError('Focal lengths must be positive')
    # Reject invalid rotation matrices rather than creating corrupted world points.
    rotations = cameras[:, :, :3]
    if not np.allclose(rotations @ rotations.transpose(0,2,1), np.eye(3), atol=.01) or not np.allclose(np.linalg.det(rotations), 1, atol=.01):
        raise ValueError('Camera rotations must be proper orthonormal rotations')
    yy,xx = np.mgrid[:h,:w]
    pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(conf)
    for i,(x1,y1,x2,y2,_,_) in enumerate(bounds):
        valid[i] &= (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
    if not valid.any():
        raise ValueError('No valid reconstructed pixels')
    threshold = np.percentile(conf[valid], confidence_percentile)
    valid &= conf >= threshold
    indices = np.argwhere(valid)
    if len(indices) > max_points:
        selected = np.sort(np.random.default_rng(0).choice(len(indices), max_points, replace=False))
        indices = indices[selected]
    points, colors, view_indices = [], [], []
    for i in range(n):
        selected = indices[indices[:,0] == i]
        if not len(selected):
            continue
        y,x = selected[:,1], selected[:,2]
        rays = pixels[y,x] @ np.linalg.inv(intrinsics[i]).T
        camera_points = rays * depth[i,y,x,None]
        # camera = R @ world + t; row-vector inverse: world = (camera-t) @ R.
        world = (camera_points - cameras[i,:,3]) @ rotations[i]
        points.append(world)
        colors.append(rgb[i,y,x])
        view_indices.append(np.full(len(selected),i))
    points = np.concatenate(points).astype(np.float32)
    colors = np.concatenate(colors)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite world coordinates')
    np.savez_compressed(directory/'geometry.npz', points=points, colors=colors,
        source_view=np.concatenate(view_indices), depth=depth, confidence=conf,
        world_to_camera=cameras, intrinsics=intrinsics, image_bounds=bounds)
    with (directory/'scene.ply').open('w') as handle:
        handle.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for xyz,color in zip(points,colors):
            handle.write(' '.join([*(f'{v:.6g}' for v in xyz), *(str(int(v)) for v in color)])+'\n')
    for i in range(n):
        Image.fromarray(rgb[i]).save(directory/f'model-input-{i:03d}.png')
    return {'point_count':len(points), 'confidence_threshold':float(threshold), 'views':n,
            'model_grid_hw':[h,w], 'units':'unscaled_model_coordinates', 'scale_meters':None,
            'camera_convention':'OpenCV world_to_camera: x-right, y-down, z-forward',
            'image_bounds_format':['x1','y1','x2','y2','prepared_width','prepared_height']}


def reconstruct(scene, output, *, model_id='facebook/VGGT-1B', max_views=3,
                confidence_percentile=30, max_points=100000):
    scene,output = Path(scene).resolve(),Path(output).resolve()
    if output.exists():
        raise ValueError('Output exists; inspect it or choose a new directory')
    if not 0 <= confidence_percentile < 100 or not 1 <= max_points <= 1000000 or not 2 <= max_views <= 8:
        raise ValueError('Use percentile in [0,100), max_points 1–1000000, max_views 2–8')
    manifest_path = scene/'scene.json'
    manifest = json.loads(manifest_path.read_text())
    frames = manifest['frames']
    if not 2 <= len(frames) <= max_views:
        raise ValueError(f'Prepare 2–{max_views} overlapping views; received {len(frames)}')
    paths=[]
    for frame in frames:
        path = (scene/frame['file']).resolve()
        if not path.is_relative_to(scene) or hashlib.sha256(path.read_bytes()).hexdigest() != frame['sha256']:
            raise ValueError('Prepared frame differs from its manifest')
        paths.append(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.reconstruct-',dir=output.parent))
    try:
        data=infer_vggt(paths,model_id)
        if np.asarray(data['depth']).shape[0] != len(paths):
            raise ValueError('Model returned a different view count')
        report=export_geometry(data,stage,confidence_percentile=confidence_percentile,max_points=max_points)
        report.update({'schema_version':1, 'representation':'colored_point_cloud', 'backend':'vggt',
            'model_id':model_id, 'runtime':data.get('runtime',{}),
            'scene_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'confidence_percentile':confidence_percentile, 'max_points':max_points,
            'limitations':['Unvalidated inferred geometry','Unknown metric scale',
                'No mesh, Gaussian splats, collision geometry, physics, or RL training']})
        (stage/'reconstruction.json').write_text(json.dumps(report,indent=2)+'\n')
        stage.rename(output)
        return report
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
