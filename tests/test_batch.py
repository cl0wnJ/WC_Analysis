import json
from pathlib import Path
import numpy as np
import pytest
import tifffile
from image_processing import Calibration
from workflow import Project
from batch_analysis import BatchItem,analyze_batch,comparison_record,export_batch,restore_batch,collect_images
from synthetic_validation import synthetic_image


def save_sample(tmp_path,name,turns=0):
    image,_,_=synthetic_image(pores=True)
    path=tmp_path/name;tifffile.imwrite(path,np.rint(np.rot90(image,turns)*255).astype('uint8'))
    return path


def test_unknown_nominal_and_per_image_scale_no_leakage(tmp_path):
    a=save_sample(tmp_path,'a.tif');b=save_sample(tmp_path,'b.tif',1)
    p=Project.open(a);q=Project.open(b)
    assert p.k is None and q.k is None
    hint=Project.open(a,length_um=50);hint.save(tmp_path/'hint.json')
    assert hint.calibration is None and Project.restore(tmp_path/'hint.json').scale_length_hint==50
    p.calibration=Calibration([[10,10],[110,10]],50,confirmed=True)
    q.calibration=Calibration([[10,10],[210,10]],50,confirmed=False)
    p.bottom=p.gray.shape[0];q.bottom=q.gray.shape[0]
    p.analyze();q.analyze()
    assert p.k==.5 and q.k is None
    records=export_batch([BatchItem(str(a),p),BatchItem(str(b),q)],tmp_path/'batch')
    assert records[0]['mean_um'] is not None and records[1]['mean_um'] is None
    q.calibration.confirmed=True
    assert q.k==.25 and p.k==.5
    loaded=restore_batch(tmp_path/'batch/batch.json')
    assert loaded[0].project.k==.5 and loaded[1].project.k is None
    assert (tmp_path/'batch/comparison.xlsx').stat().st_size>1000


def test_batch_continues_after_bad_file(tmp_path):
    good=save_sample(tmp_path,'valid.tif')
    broken=tmp_path/'broken.tif';broken.write_bytes(b'not a tiff')
    paths=collect_images([good,good,broken])
    assert len(paths)==2
    items=analyze_batch(paths,tmp_path/'output')
    assert items[0].project.rows
    assert items[1].error
    assert comparison_record(items[0])['mean_um'] is None
    assert (tmp_path/'output/batch.json').exists()


def test_old_project_schema_and_rotation_roundtrip(tmp_path):
    path=save_sample(tmp_path,'legacy.tif');p=Project.open(path,length_um=10);p.bottom=480;p.analyze()
    p.calibration=Calibration([[0,0],[100,0]],10,confirmed=True)
    doc=p.document();doc['schema_version']=1
    doc['parameters'].pop('orientation');doc.pop('detected_orientation');doc.pop('footer_limit');doc.pop('manual_edits')
    file=tmp_path/'legacy.json';file.write_text(json.dumps(doc),encoding='utf-8')
    restored=Project.restore(file)
    assert restored.orientation=='RIGHT' and restored.k==.1
    assert np.allclose([r['distance_px'] for r in restored.rows],[r['distance_px'] for r in p.rows])


@pytest.mark.parametrize('name,side',[('R-1.tif','RIGHT'),('L-2.tif','LEFT'),('U-1_LQ.tif','TOP'),('D-0(1).tif','BOTTOM')])
def test_available_sem_files(name,side):
    path=Path(__file__).resolve().parents[1]/name
    if not path.exists():pytest.skip('SEM-файл не доступен')
    p=Project.open(path,length_um=50)
    assert p.detected_orientation==side
    assert p.calibration.length_px==250 and p.k is None
    p.analyze()
    assert p.detected_orientation==side and p.rows
    for r in p.rows:
        assert r['distance_px']>0
        assert r['distance_px']==pytest.approx(np.hypot(r['p_x']-r['q_x'],r['p_y']-r['q_y']))
        assert max(r['q_y'],r['p_y'])<p.bottom
    if side=='BOTTOM':
        assert 450<np.median(p.surface[:,1])<530
        assert p.surface[:,1].min()>440  # открытая трещина при x≈160 не является S
        assert not p.diagnostics['segmentation_reliable']
        p.calibration.confirmed=True
        assert comparison_record(BatchItem(str(path),p))['mean_um'] is None
