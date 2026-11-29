import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from perception.capture import Scene
from perception.reconstruction.pipeline import export_geometry


def prediction():
    camera=np.broadcast_to(np.eye(4)[:3],(3,3,4)).copy()
    camera[1,0,3]=1
    return {'depth':np.ones((3,2,2)), 'confidence':np.ones((3,2,2)),
        'rgb':np.full((3,2,2,3),100,np.uint8),'world_to_camera':camera,
        'intrinsics':np.broadcast_to(np.eye(3),(3,3,3)).copy(),
        'image_bounds':np.array([[0,0,2,2,2,2]]*3)}


def test_unprojection_and_exports(tmp_path):
    result=export_geometry(prediction(),tmp_path,confidence_percentile=0)
    assert result['point_count']==12 and result['scale_meters'] is None
    with np.load(tmp_path/'geometry.npz') as geometry:
        first=geometry['points'][geometry['source_view']==0]
        second=geometry['points'][geometry['source_view']==1]
        np.testing.assert_allclose(first[0],[0,0,1])
        np.testing.assert_allclose(second[0],[-1,0,1])
    assert 'element vertex 12' in (tmp_path/'scene.ply').read_text()


def test_padding_and_nonfinite_depth_are_excluded(tmp_path):
    data=prediction()
    data['image_bounds'][:,0]=1
    data['depth'][0,0,1]=np.nan
    result=export_geometry(data,tmp_path,max_points=3)
    assert result['point_count']==3
    with np.load(tmp_path/'geometry.npz') as geometry:
        assert np.isfinite(geometry['points']).all()


def test_invalid_geometry_rejected(tmp_path):
    data=prediction()
    data['world_to_camera'][0,0,0]=0
    with pytest.raises(ValueError,match='rotation'):
        export_geometry(data,tmp_path)


def make_scene(tmp_path,count=3):
    images=tmp_path/'photos'
    images.mkdir()
    for i in range(count):
        Image.new('RGB',(20,20)).save(images/f'{i}.png')
    return Scene.prepare(images,tmp_path/'scene')


def test_library_pipeline_records_provenance(tmp_path,monkeypatch):
    pipeline=importlib.import_module('perception.reconstruction.pipeline')
    scene=make_scene(tmp_path)
    monkeypatch.setattr(pipeline,'infer_vggt',lambda paths,model_id: prediction())
    result=scene.reconstruct(tmp_path/'result')
    assert result['representation']=='colored_point_cloud'
    assert result['scene_manifest_sha256']==hashlib.sha256((scene.path/'scene.json').read_bytes()).hexdigest()
    assert json.loads((tmp_path/'result/reconstruction.json').read_text())['views']==3
    with pytest.raises(ValueError,match='exists'):
        scene.reconstruct(tmp_path/'result')


def test_inference_failure_leaves_no_incomplete_output(tmp_path,monkeypatch):
    pipeline=importlib.import_module('perception.reconstruction.pipeline')
    scene=make_scene(tmp_path)
    def fail(*args):
        raise RuntimeError('GPU unavailable')
    monkeypatch.setattr(pipeline,'infer_vggt',fail)
    with pytest.raises(RuntimeError):
        scene.reconstruct(tmp_path/'result')
    assert not (tmp_path/'result').exists()
    assert not list(tmp_path.glob('.reconstruct-*'))


def test_view_limit_is_checked_before_loading_model(tmp_path):
    scene=make_scene(tmp_path,4)
    with pytest.raises(ValueError,match='received 4'):
        scene.reconstruct(tmp_path/'result')
