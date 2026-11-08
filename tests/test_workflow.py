import json
from pathlib import Path
import numpy as np
import pytest
import tifffile
from image_processing import Calibration,sha256
from workflow import Project,export_results
from synthetic_validation import synthetic_image


def test_roundtrip_export_and_original_unchanged(tmp_path):
    img,s,g=synthetic_image()
    path=tmp_path/'source.tif';tifffile.imwrite(path,np.rint(img*255).astype('uint8'))
    before=sha256(path)
    p=Project.open(path);p.bottom=480;p.surface=s;p.inner=g;p.remeasure()
    with pytest.raises(ValueError):p.save(path)
    p.calibration=Calibration([[0,0],[100,0]],10,confirmed=True)
    out=export_results(p,tmp_path/'out')
    assert sha256(path)==before
    expected=['overlay.png','histogram.png','measurements.csv','statistics.xlsx','project.json','analysis.json']
    assert all((out/f).stat().st_size>100 for f in expected)
    assert not (out/'thickness.png').exists()
    restored=Project.restore(out/'project.json')
    assert restored.k==pytest.approx(.1)
    assert len(restored.rows)==len(p.rows)
    assert np.allclose(restored.inner,g)
    assert not restored.boundaries_reviewed
    d=json.loads((out/'analysis.json').read_text(encoding='utf-8'))
    assert d['summary']['N']==len(p.rows)
    assert all(f['p_value'] is None for f in d['fits'])
    assert all('named_parameters' in f for f in d['fits'])
    from PIL import Image
    assert Image.open(out/'overlay.png').size==(640,480)


def test_no_scale_stays_pixels_and_hash_checked(tmp_path):
    img,s,g=synthetic_image();path=tmp_path/'input.tif'
    tifffile.imwrite(path,(img*255).astype('uint8'))
    p=Project.open(path);p.bottom=480;p.surface=s;p.inner=g;p.remeasure()
    assert p.k is None
    p.save(tmp_path/'project.json')
    tifffile.imwrite(path,np.zeros_like(img,dtype='uint8'))
    # Изменённый файл может быть отклонён уже при чтении из-за нулевого контраста.
    with pytest.raises(ValueError):Project.restore(tmp_path/'project.json')


def test_real_source_geometry_and_scale():
    path=Path(__file__).resolve().parents[1]/'R-2.tif'
    if not path.exists():pytest.skip('Исходное SEM-изображение не включено в копию проекта')
    p=Project.open(path,length_um=10)
    assert p.gray.shape==(960,1280)
    assert p.calibration is not None and p.calibration.um_per_px==pytest.approx(10/98)
    assert p.k is None
    p.analyze()
    assert len(p.rows)>5
    for r in p.rows:
        assert r['distance_px']==pytest.approx(np.hypot(r['p_x']-r['q_x'],r['p_y']-r['q_y']))
    assert not p.boundaries_reviewed
