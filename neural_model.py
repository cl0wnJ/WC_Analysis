"""Небольшая одноканальная U-Net: обучение, независимая проверка и инференс.

PyTorch импортируется только при явном выборе нейросети. Прежнее приложение
не требует CUDA. Веса хранятся в NPZ без pickle; архитектура задаётся кодом.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime,timezone
import json
from pathlib import Path
from typing import TYPE_CHECKING,Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi

from image_processing import sha256,remove_service_marks
from neural_data import read_manifest,split_groups,inner_from_fine_mask,sample_mask,pixel_identity
from orientation import Frame,detect_orientation,validate_layer
from segmentation import SegmentationResult,detect_surface

if TYPE_CHECKING:
    import torch
    from torch import nn


def require_torch() -> Any:
    """Сообщить понятную причину отсутствия дополнительной зависимости."""
    try:import torch
    except (ImportError,OSError) as exc:
        raise RuntimeError('PyTorch не установлен или не загружается. См. NEURAL_GUIDE.md; текстурный режим остаётся доступным.') from exc
    return torch


def build_model(base: int=16) -> nn.Module:
    """U-Net с тремя масштабами и GroupNorm для малых батчей (1–4 кадра)."""
    torch=require_torch();nn=torch.nn
    if base not in (8,16,24,32):raise ValueError('Недопустимая ширина U-Net.')

    class Block(nn.Sequential):
        """Две свёртки 3×3 сохраняют размер; GroupNorm не зависит от батча."""
        def __init__(self,a: int,b: int) -> None:
            super().__init__(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
                             nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())

    class UNet(nn.Module):
        """Связи encoder→decoder возвращают мелкие детали зеренного перехода."""
        def __init__(self) -> None:
            super().__init__()
            self.e1=Block(1,base);self.e2=Block(base,base*2);self.e3=Block(base*2,base*4)
            self.bridge=Block(base*4,base*8)
            self.d3=Block(base*12,base*4);self.d2=Block(base*6,base*2);self.d1=Block(base*3,base)
            self.head=nn.Conv2d(base,1,1)

        def forward(self,x: torch.Tensor) -> torch.Tensor:
            """Один логит принадлежности крупнозернистому слою для каждого px."""
            f=torch.nn.functional
            a=self.e1(x);b=self.e2(f.max_pool2d(a,2));c=self.e3(f.max_pool2d(b,2))
            z=self.bridge(f.max_pool2d(c,2))
            z=self.d3(torch.cat((f.interpolate(z,size=c.shape[-2:],mode='bilinear',align_corners=False),c),1))
            z=self.d2(torch.cat((f.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b),1))
            return self.head(self.d1(torch.cat((f.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a),1)))

    return UNet()


def resolve_device(name: str='auto') -> str:
    """Выбрать CUDA при наличии; явно запрошенная отсутствующая CUDA — ошибка."""
    torch=require_torch()
    if name not in ('auto','cpu','cuda'):raise ValueError('Устройство: auto, cpu или cuda.')
    if name=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA недоступна: проверьте сборку PyTorch и драйвер NVIDIA.')
    return 'cuda' if name!='cpu' and torch.cuda.is_available() else 'cpu'


def hardware_info() -> dict[str,Any]:
    """Показать фактическую доступность сети и GPU без назначения модели."""
    try:
        torch=require_torch();device=resolve_device()
        return {'torch':torch.__version__,'device':device,
                'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,
                'vram_gb':torch.cuda.get_device_properties(0).total_memory/2**30 if device=='cuda' else None}
    except RuntimeError as exc:return {'device':None,'error':str(exc)}


def save_checkpoint(model: nn.Module,path: str|Path,metadata: dict[str,Any]) -> Path:
    """Сохранить только численные веса и JSON, не сериализуя исполняемый Python."""
    path=Path(path)
    if not str(path).endswith('.wcmodel.npz'):path=path.with_suffix('.wcmodel.npz')
    path.parent.mkdir(parents=True,exist_ok=True)
    arrays={'metadata':np.asarray(json.dumps(metadata,ensure_ascii=False,allow_nan=False))}
    arrays.update({'weight/'+name:value.detach().cpu().numpy() for name,value in model.state_dict().items()})
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)
    return path


def load_checkpoint(path: str|Path,device: str='auto') -> tuple[nn.Module,dict[str,Any],str]:
    """Прочитать проверяемый формат NPZ и строго сопоставить размеры весов."""
    torch=require_torch();target=resolve_device(device)
    with np.load(path,allow_pickle=False) as data:
        metadata=json.loads(str(data['metadata']))
        if metadata.get('format')!='wc-unet-v1' or metadata.get('input_channels')!=1:
            raise ValueError('Это не одноканальная модель WC U-Net поддерживаемого формата.')
        patch=int(metadata['patch_size'])
        if not 64<=patch<=512 or patch%8:raise ValueError('Некорректный размер патча в модели.')
        if metadata.get('normalization')!='(gray_0_1 - 0.5) / 0.25':raise ValueError('Неизвестная нормировка модели.')
        model=build_model(int(metadata['base_channels']))
        state={key:torch.from_numpy(np.array(data['weight/'+key],copy=True)) for key in model.state_dict()}
        if any(not torch.isfinite(value).all() for value in state.values()):raise ValueError('Веса содержат NaN/inf.')
        model.load_state_dict(state,strict=True)
    return model.to(target).eval(),metadata,target


def predict_probability(model: nn.Module,image: NDArray,patch: int=256,device: str='cpu') -> NDArray[np.float32]:
    """Полное разрешение, перекрывающиеся плитки и весовое сшивание без ресайза."""
    torch=require_torch()
    if not 64<=patch<=512 or patch%8:raise ValueError('Патч должен быть кратен 8 и лежать в [64,512].')
    h,w=image.shape;pad=patch//4
    padded=np.pad(image,((pad,pad+max(0,patch-h)),(pad,pad+max(0,patch-w))),mode='reflect')
    hh,ww=padded.shape;stride=patch//2
    ys=sorted(set(range(0,hh-patch+1,stride))|{hh-patch})
    xs=sorted(set(range(0,ww-patch+1,stride))|{ww-patch})
    axis=np.maximum(np.hanning(patch),.02);weight=np.outer(axis,axis).astype(np.float32)
    total=np.zeros((hh,ww),np.float32);den=np.zeros_like(total)
    model.eval()
    with torch.inference_mode():
        for y in ys:
            for x in xs:
                array=np.ascontiguousarray((padded[y:y+patch,x:x+patch]-.5)/.25,dtype=np.float32)
                tensor=torch.from_numpy(array)[None,None].to(device)
                probability=torch.sigmoid(model(tensor))[0,0].float().cpu().numpy()
                total[y:y+patch,x:x+patch]+=probability*weight;den[y:y+patch,x:x+patch]+=weight
    probability=total/np.maximum(den,1e-8)
    if not np.isfinite(probability).all():raise ValueError('Сеть вернула NaN/inf вместо карты вероятностей.')
    return probability[pad:pad+h,pad:pad+w]


def normalize_sem_brightness(image: NDArray,sample: NDArray[np.bool_],reference: float=.6) -> tuple[NDArray[np.float32],float]:
    """Компенсировать различие яркости SEM одним коэффициентом по образцу.

    Геометрия и исходные интенсивности не изменяются. Внешний фон, буквы
    и глубокие поры не участвуют в оценке; это входное преобразование сети.
    """
    values=image[sample&(image>.1)]
    if len(values)<100:raise ValueError('Недостаточно видимых пикселей образца для коррекции яркости.')
    gain=float(np.clip(reference/max(float(np.median(values)),.05),.4,3))
    return np.clip(image*gain,0,1).astype(np.float32),gain


def train_model(directory: str|Path,output: str|Path,*,epochs: int=30,steps_per_epoch: int=24,
                patch: int=256,batch_size: int=2,base: int=16,device: str='auto',seed: int=42,
                callback: Callable[[dict[str,Any]],None]|None=None,
                cancelled: Callable[[],bool]|None=None,validation_fraction: float=.2,
                initial_model: str|Path|None=None) -> Path:
    """Обучить по подтверждённым маскам; валидация — по целым группам.

    На единственном кадре обучение разрешено как эксперимент, но метрика
    независимой проверки остаётся None. Обучающая Dice не выдаётся за val Dice.
    """
    torch=require_torch();target=resolve_device(device)
    if not 1<=epochs<=1000 or not 1<=steps_per_epoch<=1000:raise ValueError('Некорректное число эпох/шагов.')
    if not 1<=batch_size<=8 or not 64<=patch<=512 or patch%8:raise ValueError('Некорректные батч или размер патча.')
    if not 0<=validation_fraction<1:raise ValueError('Доля независимой проверки должна лежать в [0,1).')
    destination=Path(output)
    if not str(destination).endswith('.wcmodel.npz'):destination=destination.with_suffix('.wcmodel.npz')
    if initial_model and destination.resolve()==Path(initial_model).resolve():
        raise ValueError('Для дообучения укажите новый файл: исходная модель сохраняется.')
    records=read_manifest(directory)
    if not records:raise ValueError('Нет подтверждённых обучающих разметок.')
    if any(not r.get('annotation_confirmed') for r in records):raise ValueError('В выборке есть неподтверждённые маски.')
    arrays=[];boundary=[]
    for record in records:
        data_path=(Path(directory)/record['data']).resolve()
        if not data_path.is_relative_to(Path(directory).resolve()):raise ValueError('Файл маски выходит за каталог выборки.')
        if sha256(data_path)!=record['data_sha256']:raise ValueError('Обучающий NPZ изменился: добавьте разметку повторно.')
        with np.load(data_path,allow_pickle=False) as data:
            image=np.array(data['image'],np.float32);labels=np.array(data['labels'],np.uint8)
        if image.shape!=labels.shape or image.ndim!=2 or not np.isfinite(image).all():raise ValueError('Некорректная пара изображения/маски.')
        if not np.isin(labels,[0,1,255]).all():raise ValueError('Маска содержит неизвестные классы.')
        identity=pixel_identity(image)
        if record.get('pixel_id') and record['pixel_id']!=identity:raise ValueError('ID пикселей не совпадает с обучающим файлом.')
        record['pixel_id']=identity
        # Нормировка по образцу задаётся одинаково при обучении и анализе.
        image,_=normalize_sem_brightness(image,labels!=255)
        arrays.append((image,labels))
        edge=ndi.binary_dilation(labels==1)&(labels==0)
        boundary.append(np.argwhere(edge))
    # Даже при обучении на всех примерах сначала проверяем идентичность групп.
    split_groups(records,seed=seed)
    train_ids,val_ids=split_groups(records,fraction=validation_fraction,seed=seed) if validation_fraction else (list(range(len(records))),[])
    torch.manual_seed(seed)
    if target=='cuda':torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats()
    rng=np.random.default_rng(seed);prior={};parent_hash=None
    if initial_model:
        model,prior,_=load_checkpoint(initial_model,target);base=int(prior['base_channels']);parent_hash=sha256(initial_model)
        prior_sources=set(prior.get('train_sources',[])+prior.get('validation_sources',[])+prior.get('prior_seen_sources',[]))
        prior_pixels=set(prior.get('train_pixel_ids',[])+prior.get('validation_pixel_ids',[])+prior.get('prior_seen_pixel_ids',[]))
        prior_groups=set(prior.get('train_groups',[])+prior.get('validation_groups',[])+prior.get('prior_seen_groups',[]))
        if any(records[i]['source_id'] in prior_sources or records[i].get('pixel_id') in prior_pixels
               or (records[i].get('group_id') or records[i]['source_id']) in prior_groups for i in val_ids):
            raise ValueError('Начальная модель уже видела проверочную группу. Нужны новые независимые группы или явное обучение без валидации.')
    else:model=build_model(base).to(target)
    learning_rate=3e-4 if initial_model else 1e-3
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=1e-4)
    history=[];best_score=-np.inf;best_state=None

    def make_batch() -> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
        """Чаще брать окрестность границы; все аугментации остаются в train-группе."""
        images=[];masks=[];valids=[]
        for _ in range(batch_size):
            index=int(rng.choice(train_ids));image,mask=arrays[index];h,w=image.shape
            if len(boundary[index]) and rng.random()<.75:
                y,x=boundary[index][int(rng.integers(len(boundary[index])))];y+=rng.integers(-patch//4,patch//4+1);x+=rng.integers(-patch//4,patch//4+1)
            else:y=int(rng.integers(h));x=int(rng.integers(w))
            y0=int(np.clip(y-patch//2,0,max(0,h-patch)));x0=int(np.clip(x-patch//2,0,max(0,w-patch)))
            a=image[y0:y0+patch,x0:x0+patch];b=mask[y0:y0+patch,x0:x0+patch]
            a=np.pad(a,((0,patch-a.shape[0]),(0,patch-a.shape[1])),mode='reflect')
            b=np.pad(b,((0,patch-b.shape[0]),(0,patch-b.shape[1])),constant_values=255)
            turns=int(rng.integers(4));a=np.rot90(a,turns);b=np.rot90(b,turns)
            if rng.random()<.5:a=a[:,::-1];b=b[:,::-1]
            a=np.clip((a-.5)*rng.uniform(.8,1.2)+.5+rng.uniform(-.06,.06)+rng.normal(0,.008,a.shape),0,1)
            images.append((a-.5)/.25);masks.append(b==1);valids.append(b!=255)
        return tuple(torch.from_numpy(np.asarray(a,dtype=np.float32))[:,None].to(target) for a in (images,masks,valids))

    for epoch in range(1,epochs+1):
        model.train();losses=[]
        for _ in range(steps_per_epoch):
            if cancelled and cancelled():raise InterruptedError('Обучение остановлено; готовая модель не заменена.')
            x,y,valid=make_batch();optimizer.zero_grad(set_to_none=True);logits=model(x)
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')
            probability=torch.sigmoid(logits);den=valid.sum().clamp_min(1)
            dice=1-(2*(probability*y*valid).sum()+1)/((probability*valid).sum()+(y*valid).sum()+1)
            loss=(bce*valid).sum()/den+dice
            if not torch.isfinite(loss):raise RuntimeError('Обучение дало NaN/inf; уменьшите learning rate/патч.')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
        val_dice=None
        if val_ids:
            values=[]
            for index in val_ids:
                image,labels=arrays[index];prob=predict_probability(model,image,patch,target)
                valid=labels!=255;pred=(prob>=.5)&valid;truth=(labels==1)&valid
                values.append(float((2*np.count_nonzero(pred&truth)+1)/(pred.sum()+truth.sum()+1)))
            val_dice=float(np.mean(values))
        score=val_dice if val_dice is not None else -float(np.mean(losses))
        if score>best_score:
            best_score=score;best_state={name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
        entry={'epoch':epoch,'loss':float(np.mean(losses)),'validation_dice':val_dice}
        history.append(entry)
        if callback:callback(entry)
    model.load_state_dict(best_state)
    groups=lambda indices:sorted({records[i].get('group_id') or records[i]['source_id'] for i in indices})
    metadata={'format':'wc-unet-v1','input_channels':1,'base_channels':base,'patch_size':patch,
              'normalization':'(gray_0_1 - 0.5) / 0.25','seed':seed,'epochs':epochs,
              'initial_model_sha256':parent_hash,'learning_rate':learning_rate,
              'total_epochs':int(prior.get('total_epochs',prior.get('epochs',0)))+epochs,
              'prior_seen_sources':sorted(set(prior.get('train_sources',[])+prior.get('validation_sources',[])+prior.get('prior_seen_sources',[]))),
              'prior_seen_pixel_ids':sorted(set(prior.get('train_pixel_ids',[])+prior.get('validation_pixel_ids',[])+prior.get('prior_seen_pixel_ids',[]))),
              'prior_seen_groups':sorted(set(prior.get('train_groups',[])+prior.get('validation_groups',[])+prior.get('prior_seen_groups',[]))),
              'photometry':'sample_median_gain_v1','reference_sample_median':.6,
              'validation_fraction':validation_fraction,
              'steps_per_epoch':steps_per_epoch,'batch_size':batch_size,'history':history,
              'train_sources':[records[i]['source_id'] for i in train_ids],
              'validation_sources':[records[i]['source_id'] for i in val_ids],
              'train_pixel_ids':[records[i].get('pixel_id') for i in train_ids if records[i].get('pixel_id')],
              'validation_pixel_ids':[records[i].get('pixel_id') for i in val_ids if records[i].get('pixel_id')],
              'train_groups':groups(train_ids),'validation_groups':groups(val_ids),
              'validation_dice':float(best_score) if val_ids else None,
              'validation_note':('Независимая проверка явно отключена; это обучающая подгонка.' if validation_fraction==0 else
                                 'Нет независимой проверки: единственная группа.') if not val_ids else 'Разделение по группам; это не металлографическая аттестация.',
              'data_hashes':[record['data_sha256'] for record in records],
              'device_used':target,'torch_version':torch.__version__,
              'peak_vram_mb':torch.cuda.max_memory_allocated()/2**20 if target=='cuda' else None,
              'created_utc':datetime.now(timezone.utc).isoformat()}
    return save_checkpoint(model,output,metadata)


def segment_neural(gray: NDArray,bottom: int,model_path: str|Path,*,orientation: str='AUTO',
                    surface: NDArray|None=None,valid: NDArray|None=None,device: str='auto',
                    image_hash: str='') -> SegmentationResult:
    """Прогноз области → связный контур G → прежняя геометрия измерения.

    Виденный при обучении/подборе модели кадр не получает автоматическую
    аттестацию. На единственной разметке любой результат остаётся экспериментом.
    """
    if not 32<=bottom<=gray.shape[0]:raise ValueError('Некорректная ROI.')
    found=detect_orientation(gray,bottom,valid);side=found.side if orientation=='AUTO' else orientation
    if side is None:raise ValueError(found.warning)
    frame=Frame((bottom,gray.shape[1]),side);roi=frame.image(gray[:bottom])
    s=frame.to_canonical(surface) if surface is not None else detect_surface(roi,len(roi))[0]
    mask=frame.image(valid[:bottom]) if valid is not None else np.ones_like(roi,bool)
    roi=remove_service_marks(roi,mask)
    sample=sample_mask(s,roi.shape)
    model,metadata,target=load_checkpoint(model_path,device)
    gain=1.;fallback=False
    if metadata.get('photometry')=='sample_median_gain_v1':
        roi,gain=normalize_sem_brightness(roi,sample&mask,float(metadata.get('reference_sample_median',.6)))
    probability=predict_probability(model,roi,int(metadata['patch_size']),target)
    fine=(probability<.5)&sample
    # Удаляются только небольшие дырки внутри fine-компоненты. Сам контур
    # не сводится к средней координате: выступы крупного зерна сохраняются.
    try:g=inner_from_fine_mask(fine)
    except ValueError:
        if metadata.get('photometry'):raise
        # Старая модель обучалась без нормировки. Повторная попытка разрешена
        # с явной диагностикой и никогда не получает положительный автостатус.
        corrected,gain=normalize_sem_brightness(roi,sample&mask)
        probability=predict_probability(model,corrected,int(metadata['patch_size']),target)
        g=inner_from_fine_mask((probability<.5)&sample);fallback=True
    s=frame.to_original(s);g=frame.to_original(g)
    validate_layer(s,g,(bottom,gray.shape[1]),side)
    seen=(image_hash in metadata.get('train_sources',[])+metadata.get('validation_sources',[])+metadata.get('prior_seen_sources',[]) or
          pixel_identity(gray[:bottom]) in metadata.get('train_pixel_ids',[])+metadata.get('validation_pixel_ids',[])+metadata.get('prior_seen_pixel_ids',[]))
    heldout=(len(metadata.get('train_groups',[]))>=2 and len(metadata.get('validation_groups',[]))>=1
             and metadata.get('validation_dice') is not None and metadata['validation_dice']>=.9)
    if fallback:note='Применена коррекция яркости для старой модели; результат необходимо проверить вручную.'
    elif seen:note='Кадр использовался для обучения/выбора модели: это демонстрация, а не независимая проверка.'
    elif not heldout:note='Нет достаточной независимой проверки модели: нужны дополнительные размеченные группы.'
    else:note='Нейросетевой контур предварительный; независимая метрика не доказывает физический смысл перехода.'
    confidence=float(np.mean(np.abs(probability-.5)*2))
    diagnostics={'segmentation_backend':'neural','boundary_representation':'polyline',
                 'orientation':side,'orientation_scores':found.scores,'canonical_turns_ccw':frame.turns,
                 'coordinate_system':'original_xy','model_sha256':sha256(model_path),
                 'model_path':str(Path(model_path).resolve()),'model_device':target,
                 'model_validation_dice':metadata.get('validation_dice'),'model_training_image':seen,
                 'photometric_gain':gain,'legacy_photometry_retry':fallback,
                 'model_warning':note,'segmentation_reliable':bool(heldout and not seen and not fallback)}
    return SegmentationResult(s,g,confidence,[note,'Вероятность сети не является аттестованной погрешностью положения G.'],diagnostics)
