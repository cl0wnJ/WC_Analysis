"""Разметка отделена от входных пикселей; изгибы G и группы не теряются."""
from pathlib import Path
import cv2
import numpy as np
import pytest
import tifffile

from neural_data import import_red_annotation,read_manifest,save_sample,split_groups,pixel_identity
from orientation import Frame
from image_processing import sha256
from test_quality_control import automatic_project


def pair(tmp_path: Path,side: str='BOTTOM') -> tuple[Path,Path,int]:
    """Контрольный кадр с нависанием G и красной линией, а не реальный WC."""
    rng=np.random.default_rng(8);h,w=200,320
    image=np.clip(150+rng.normal(0,16,(h,w)),70,210).astype(np.uint8);image[:,270:]=0
    shape=(w,h) if side in ('TOP','BOTTOM') else (h,w);frame=Frame(shape,side)
    raw=np.rot90(image,-frame.turns).copy()
    points=frame.to_original([[135,0],[135,40],[115,55],[150,80],[150,60],[175,85],[145,120],[135,199]])
    rgb=cv2.cvtColor(raw,cv2.COLOR_GRAY2RGB)
    cv2.polylines(rgb,[np.rint(points).astype(np.int32)],False,(170,0,30),2)
    raw=np.pad(raw,((0,80),(0,0)));rgb=np.pad(rgb,((0,80),(0,0),(0,0)))
    a=tmp_path/'raw.tif';b=tmp_path/'marked.tif';tifffile.imwrite(a,raw);tifffile.imwrite(b,rgb)
    return a,b,shape[0]


@pytest.mark.parametrize('side',['RIGHT','LEFT','TOP','BOTTOM'])
def test_red_import_preserves_fold_and_never_trains_on_line(tmp_path,side):
    raw,marked,bottom=pair(tmp_path,side);before=sha256(raw)
    p=import_red_annotation(raw,marked,tmp_path/'dataset',bottom=bottom,orientation=side)
    canonical=p.frame.to_canonical(p.inner)
    assert np.any(np.diff(canonical[:,1])<0)  # обратный участок не усреднён.
    assert not p.boundaries_reviewed and p.rows
    assert any(c.key=='continuity' and c.passed for c in p.quality_report.checks)
    record=read_manifest(tmp_path/'dataset')[0]
    with np.load(tmp_path/'dataset'/record['data'],allow_pickle=False) as data:
        assert data['image'].ndim==2 and data['image'].shape[0]==bottom
        assert np.array_equal(data['image'],p.gray[:bottom])
        assert set(np.unique(data['labels']))=={0,1,255}
    assert sha256(raw)==before


def test_reject_unrelated_or_missing_red_annotation(tmp_path):
    raw,marked,bottom=pair(tmp_path)
    with pytest.raises(ValueError,match='красная'):import_red_annotation(raw,raw,tmp_path/'bad',bottom=bottom,orientation='BOTTOM')
    with pytest.raises(ValueError,match='оригинала'):import_red_annotation(marked,marked,tmp_path/'bad',bottom=bottom,orientation='BOTTOM')
    rgb=tifffile.imread(marked);rgb[:300:2,:,:]=20;tifffile.imwrite(marked,rgb)
    with pytest.raises(ValueError,match='другому'):import_red_annotation(raw,marked,tmp_path/'bad',bottom=bottom,orientation='BOTTOM')


def test_group_split_no_source_or_pixel_leakage():
    records=[{'source_id':str(i),'pixel_id':str(i),'group_id':str(i//2)} for i in range(8)]
    train,val=split_groups(records)
    assert train and val
    assert not {records[i]['group_id'] for i in train}&{records[i]['group_id'] for i in val}
    assert split_groups(records[:2])[1]==[]
    duplicate=[{'source_id':'one','pixel_id':'same','group_id':'a'},
               {'source_id':'two','pixel_id':'same','group_id':'b'}]
    with pytest.raises(ValueError,match='Копии'):split_groups(duplicate)
    image=np.arange(80,dtype=float).reshape(8,10)/80
    assert len({pixel_identity(np.rot90(image,k)) for k in range(4)})==1


def test_unreviewed_automatic_project_not_used_as_truth(tmp_path):
    p=automatic_project(tmp_path)
    with pytest.raises(ValueError,match='проверьте'):save_sample(p,tmp_path/'data')
