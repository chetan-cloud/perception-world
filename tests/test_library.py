import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from perception.capture import Scene
from perception.capture.sam2_backend import validate_points
from perception.capture.segment import segment


def test_capture_import_is_lightweight():
    subprocess.run([sys.executable, '-c', "from perception.capture import Scene; import sys; assert 'torch' not in sys.modules; assert 'gymnasium' not in sys.modules; assert 'sam2' not in sys.modules"], check=True)


def test_scene_small_preset_and_reopen(tmp_path):
    source = tmp_path / 'photos'
    source.mkdir()
    for i in range(20):
        Image.new('RGB', (80, 60), (i, 80, 120)).save(source / f'{i:03}.png')
    scene = Scene.prepare(source, tmp_path / 'scene')
    assert len(scene.manifest['frames']) == 16
    assert Scene.open(scene.path).manifest == scene.manifest
    with pytest.raises(ValueError):
        Scene.prepare(source, tmp_path / 'other', preset='huge')
    with pytest.raises(ValueError, match='points'):
        scene.segment(tmp_path / 'tracks')
    assert not (tmp_path / 'tracks').exists()


@pytest.mark.parametrize('points', [None, [], [[1]], [[float('nan'), 2]], [[-1, 2]], [[1,2]]*5])
def test_invalid_point_prompts(points):
    with pytest.raises(ValueError):
        validate_points(points)


def test_no_fabricated_confidence_for_sam2(tmp_path):
    photo = tmp_path / 'photo.png'
    Image.new('RGB', (40, 30)).save(photo)
    scene = Scene.prepare(photo, tmp_path / 'scene')
    mask = np.zeros((1, 1, 30, 40), bool)
    mask[:, :, 5:15, 5:15] = True
    result = segment(scene.path, tmp_path / 'tracks', 'annotated', backend='sam2', outputs=[(0, {
        'out_obj_ids': [1], 'out_binary_masks': mask, 'out_probs': [None]})])
    assert result['objects'][0]['observations'][0]['score'] is None
    assert result['backend'] == 'external_test_outputs'


@pytest.mark.parametrize("notebook_path", ["notebooks/capture_colab.ipynb", "notebooks/reconstruct_colab.ipynb"])
def test_notebook_syntax_and_clean_outputs(notebook_path):
    notebook = json.loads(Path(notebook_path).read_text())
    assert notebook['nbformat'] == 4
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            assert cell['outputs'] == [] and cell['execution_count'] is None
            source = ''.join(cell['source'])
            ast.parse('\n'.join(line for line in source.splitlines() if not line.lstrip().startswith('%')))
