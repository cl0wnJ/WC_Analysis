"""Численная U-Net, безопасный формат весов и запрет ложной валидации."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest

from neural_data import pixel_identity,split_groups
from image_processing import sha256


def torch_module():
    """Базовое приложение проверяется и без дополнительной зависимости."""
    torch=pytest.importorskip('torch');torch.set_num_threads(2);return torch


def dataset(tmp_path: Path,count: int=1) -> Path:
    """Небольшие синтетические классы; не экспериментальные фотографии."""
    root=tmp_path/'dataset';root.mkdir();records=[]
    for i in range(count):
        image=np.random.default_rng(i).uniform(.2,.8,(96,128)).astype(np.float32)
        labels=np.zeros(image.shape,np.uint8);labels[:,64:112]=1;labels[:,112:]=255
        file=root/f'{i}.npz';np.savez_compressed(file,image=image,labels=labels)
        records.append({'source_id':str(i),'pixel_id':pixel_identity(image),'data':file.name,
                        'data_sha256':sha256(file),'group_id':str(i),'annotation_confirmed':True})
    (root/'manifest.json').write_text(json.dumps({'schema_version':1,'samples':records}),encoding='utf-8')
    return root


def test_missing_torch_has_actionable_error(monkeypatch):
    from neural_model import require_torch
    monkeypatch.setitem(sys.modules,'torch',None)
    with pytest.raises(RuntimeError,match='PyTorch'):require_torch()


def test_training_single_group_has_no_validation_and_checkpoint_matches(tmp_path):
    torch_module()
    from neural_model import train_model,load_checkpoint,predict_probability
    data=dataset(tmp_path)
    path=train_model(data,tmp_path/'small',epochs=1,steps_per_epoch=1,patch=64,batch_size=1,base=8,device='cpu')
    model,meta,device=load_checkpoint(path,'cpu')
    assert meta['validation_dice'] is None and meta['validation_groups']==[]
    assert len(meta['train_groups'])==1 and meta['history'][0]['validation_dice'] is None
    image=np.random.default_rng(19).uniform(0,1,(97,131)).astype(np.float32)
    probability=predict_probability(model,image,64,device)
    assert probability.shape==image.shape and np.isfinite(probability).all()
    assert probability.min()>=0 and probability.max()<=1
    same,_,_=load_checkpoint(path,'cpu')
    assert np.allclose(probability,predict_probability(same,image,64,'cpu'))


def test_heldout_groups_and_cancel_do_not_replace_model(tmp_path):
    torch_module()
    from neural_model import train_model,load_checkpoint
    data=dataset(tmp_path,3)
    path=train_model(data,tmp_path/'tested',epochs=1,steps_per_epoch=1,patch=64,batch_size=1,base=8,device='cpu')
    _,meta,_=load_checkpoint(path,'cpu');before=sha256(path)
    assert meta['validation_dice'] is not None
    assert not set(meta['train_groups'])&set(meta['validation_groups'])
    with pytest.raises(InterruptedError):train_model(data,path,epochs=1,steps_per_epoch=1,patch=64,batch_size=1,base=8,device='cpu',cancelled=lambda:True)
    assert sha256(path)==before


def test_fine_tuning_keeps_parent_and_cannot_reuse_its_seen_validation(tmp_path):
    torch_module()
    from neural_model import train_model,load_checkpoint
    data=dataset(tmp_path,2)
    parent=train_model(data,tmp_path/'parent',epochs=1,steps_per_epoch=1,patch=64,batch_size=1,base=8,device='cpu',validation_fraction=0)
    before=sha256(parent)
    with pytest.raises(ValueError,match='новый файл'):
        train_model(data,parent,epochs=1,steps_per_epoch=1,patch=64,batch_size=1,device='cpu',initial_model=parent)
    with pytest.raises(ValueError,match='проверочную группу'):
        train_model(data,tmp_path/'leaked',epochs=1,steps_per_epoch=1,patch=64,batch_size=1,device='cpu',initial_model=parent)
    path=train_model(data,tmp_path/'refined',epochs=1,steps_per_epoch=1,patch=64,batch_size=1,device='cpu',initial_model=parent,validation_fraction=0)
    _,metadata,_=load_checkpoint(path,'cpu')
    assert sha256(parent)==before and metadata['initial_model_sha256']==before
    assert metadata['validation_dice'] is None and len(metadata['prior_seen_sources'])==2


@pytest.mark.parametrize('side',['RIGHT','LEFT','TOP','BOTTOM'])
def test_neural_mask_returns_original_coordinates_and_unvalidated_state(tmp_path,monkeypatch,side):
    import cv2
    import neural_model
    from orientation import Frame
    from measurements import measure
    image=np.full((180,260),.5,np.float32);image[:,230:]=0
    fine=np.zeros(image.shape,np.uint8)
    boundary=np.array([[110,0],[110,60],[140,90],[140,70],[165,100],[110,179]],np.int32)
    cv2.fillPoly(fine,[np.vstack(([[0,0]],boundary,[[0,179]]))],1)
    probability=np.where(fine,.05,.95).astype(np.float32)
    shape=(260,180) if side in ('TOP','BOTTOM') else (180,260);frame=Frame(shape,side)
    raw=np.rot90(image,-frame.turns).copy();model_path=tmp_path/'mock.wcmodel.npz';model_path.write_bytes(b'mock')
    meta={'patch_size':64,'train_sources':['training'],'validation_sources':[],
          'train_groups':['only'],'validation_groups':[],'validation_dice':None}
    monkeypatch.setattr(neural_model,'load_checkpoint',lambda *args:(None,meta,'cpu'))
    monkeypatch.setattr(neural_model,'predict_probability',lambda *args:probability)
    result=neural_model.segment_neural(raw,len(raw),model_path,orientation=side,image_hash='training')
    assert not result.diagnostics['segmentation_reliable'] and result.diagnostics['model_training_image']
    assert result.diagnostics['boundary_representation']=='polyline'
    canonical=frame.to_canonical(result.inner)
    assert np.any(np.diff(canonical[:,1])<0)
    before=measure(frame.to_canonical(result.surface),canonical,10)
    after=measure(result.surface,result.inner,10)
    assert np.allclose([r['distance_px'] for r in before],[r['distance_px'] for r in after],atol=1e-8)
