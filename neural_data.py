"""Разметки WC для нейросети: исходные серые кадры, маски и группы проверки.

Красная линия извлекается только из размеченной копии. На вход сети всегда
поступает чистый исходник: цветная линия не должна стать подсказкой модели.
0 — мелкозернистая структура, 1 — слой, 255 — фон/подписи/исключения.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime,timezone
import json
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING,Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage as ndi

from image_processing import sha256
from orientation import Frame,validate_layer

if TYPE_CHECKING:
    from workflow import Project


def pixel_identity(gray: NDArray) -> str:
    """ID рабочих пикселей, устойчивый к переименованию и поворотам на 90°.

    Сжатие/метаданные TIFF не должны превращать копию кадра в независимый
    образец. Производные кропы другого размера объединяются ручным group_id.
    """
    image=np.rint(np.clip(gray,0,1)*255).astype(np.uint8)
    variants=[]
    for turns in range(4):
        rotated=np.ascontiguousarray(np.rot90(image,turns))
        variants.append(hashlib.sha256(str(rotated.shape).encode()+rotated.tobytes()).hexdigest())
    return min(variants)


def sample_mask(surface: NDArray,shape: tuple[int,int]) -> NDArray[np.bool_]:
    """Образец в каноническом виде: слева от поверхности x=S(y)."""
    h,w=shape;s=surface[np.argsort(surface[:,1])]
    return np.arange(w)[None,:] <= np.interp(np.arange(h),s[:,1],s[:,0])[:,None]


def inner_from_fine_mask(fine: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Выделить открытую границу, сохранив выступы и обратные участки пути.

    Используется упорядоченный контур связной области, а не одна точка на
    каждую строку. Это сохраняет нависание зерна в отличие от графика x(y).
    """
    labels,_=ndi.label(fine)
    ids,counts=np.unique(labels[:,0],return_counts=True)
    scores=[(int(n),int(i)) for i,n in zip(ids,counts) if i]
    if not scores:raise ValueError('Мелкозернистая область не связана с внутренним краем ROI.')
    _,ident=max(scores);component=ndi.binary_fill_holes(labels==ident)
    if np.mean(component[:,0])<.95:
        raise ValueError('Граница не покрывает поле: проверьте разметку или обучите модель на дополнительных кадрах.')
    contours,_=cv2.findContours(component.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:raise ValueError('Контур перехода не найден.')
    contour=max(contours,key=cv2.contourArea)[:,0,:].astype(float)
    h,w=fine.shape
    keep=(contour[:,0]>0)&(contour[:,0]<w-1)&(contour[:,1]>0)&(contour[:,1]<h-1)
    # Замкнутый контур может начинаться внутри полезного участка: циклически
    # сдвигаем в точку разрыва перед поиском самой длинной непрерывной цепочки.
    if not (~keep).any():raise ValueError('Не удалось открыть контур у края ROI.')
    cut=int(np.flatnonzero(~keep)[0]);contour=np.roll(contour,-cut,axis=0);keep=np.roll(keep,-cut)
    indices=np.flatnonzero(keep)
    chains=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
    chain=max(chains,key=len)
    if len(chain)<2:raise ValueError('Слишком короткая граница перехода.')
    path=contour[chain]
    if np.ptp(path[:,1])<h-5:
        raise ValueError('Переход упирается в край образца или разорван; нужен ручной ориентир.')
    if path[0,1]>path[-1,1]:path=path[::-1]
    path=cv2.approxPolyDP(path.astype(np.float32).reshape(-1,1,2),.6,False)[:,0,:].astype(float)
    return np.vstack(([path[0,0],0],path,[path[-1,0],h-1]))


def labels_from_project(project: Project) -> NDArray[np.uint8]:
    """Растеризовать физическую область между S и G; подписи не обучают сеть."""
    validate_layer(project.surface,project.inner,(project.bottom,project.gray.shape[1]),project.resolved_orientation)
    h,w=project.gray.shape;mask=np.zeros((h,w),np.uint8)
    polygon=np.vstack((project.surface,project.inner[::-1]))
    cv2.fillPoly(mask,[np.rint(polygon).astype(np.int32)],1)
    frame=project.frame;sample=sample_mask(frame.to_canonical(project.surface),frame.canonical_shape)
    allowed=project.valid.copy();allowed[:project.bottom]&=np.rot90(sample,-frame.turns)
    mask[~allowed]=255
    return mask


def read_manifest(directory: str|Path) -> list[dict[str,Any]]:
    """Прочитать список независимых исходников; пустая папка — пустая выборка."""
    path=Path(directory)/'manifest.json'
    if not path.exists():return []
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema_version')!=1:raise ValueError('Неизвестная версия обучающей выборки.')
    return data['samples']


def save_sample(project: Project,directory: str|Path,*,group_id: str='',
                annotation_confirmed: bool=False,label_source: str='reviewed_project') -> Path:
    """Сохранить подтверждённую разметку, не назначая проекту ручные флаги.

    Повторные правки одного исходника заменяют его пример; все его кропы и
    повороты принадлежат одной группе. Разделять их между train/val нельзя.
    """
    if not (project.boundaries_reviewed or annotation_confirmed):
        raise ValueError('Сначала визуально проверьте границы и подтвердите добавление разметки.')
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    with Image.open(project.image_path) as original:
        rgb=np.asarray(original.convert('RGB'),dtype=np.int16)[:project.bottom]
    colored=(rgb[:,:,0]>80)&(rgb[:,:,0]>rgb[:,:,1]+45)&(rgb[:,:,0]>rgb[:,:,2]+45)
    if np.count_nonzero(colored)>50:
        raise ValueError('Исходник содержит красную разметку. Для обучения нужен чистый серый кадр.')
    mask=labels_from_project(project)
    if np.count_nonzero(mask==0)<100 or np.count_nonzero(mask==1)<100:
        raise ValueError('В разметке должны присутствовать обе структуры.')
    filename=project.image_hash+'.npz';target=out/filename
    if target.resolve()==Path(project.image_path).resolve():raise ValueError('Нельзя перезаписать оригинал.')
    # Сохраняется только ROI; служебная полоса вообще не попадает в патчи.
    np.savez_compressed(target,image=project.gray[:project.bottom].astype(np.float32),labels=mask[:project.bottom])
    identity=pixel_identity(project.gray[:project.bottom])
    record={'source_id':project.image_hash,'pixel_id':identity,'image_path':project.image_path,'data':filename,
            'data_sha256':sha256(target),'group_id':group_id.strip() or identity,
            'orientation':project.resolved_orientation,'bottom':project.bottom,
            'label_source':label_source,'annotation_confirmed':True,
            'calibration':project.calibration.to_dict() if project.calibration else None,
            'created_utc':datetime.now(timezone.utc).isoformat()}
    records=[r for r in read_manifest(out) if r['source_id']!=project.image_hash]+[record]
    (out/'manifest.json').write_text(json.dumps({'schema_version':1,'samples':records},ensure_ascii=False,indent=2),encoding='utf-8')
    return target


def import_red_annotation(raw_path: str|Path,marked_path: str|Path,directory: str|Path|None,
                          *,length_um: float|None=None,bottom: int|None=None,
                          orientation: str='AUTO',group_id: str='') -> Project:
    """Импортировать красную линию с проверкой совпадения чистого/размеченного кадра.

    Явный вызов означает, что оператор выбрал правильную обучающую разметку;
    это не подтверждает автоматически масштаб или измерения проекта.
    """
    from workflow import Project
    with Image.open(raw_path) as image:a=np.asarray(image.convert('RGB'),dtype=np.int16)
    with Image.open(marked_path) as image:b=np.asarray(image.convert('RGB'),dtype=np.int16)
    if a.shape!=b.shape:raise ValueError('Оригинал и разметка имеют разные размеры.')
    raw_red=(a[:,:,0]>80)&(a[:,:,0]>a[:,:,1]+45)&(a[:,:,0]>a[:,:,2]+45)
    if np.count_nonzero(raw_red)>50:raise ValueError('Вместо чистого оригинала выбрана копия с красной разметкой.')
    red=(b[:,:,0]>80)&(b[:,:,0]>b[:,:,1]+45)&(b[:,:,0]>b[:,:,2]+45)
    if np.count_nonzero(red)<50:raise ValueError('В размеченной копии не найдена непрерывная красная линия.')
    outside=~ndi.binary_dilation(red,iterations=3)
    if np.median(np.abs(a-b)[outside])>2 or np.mean(np.max(np.abs(a-b),axis=2)[outside]>8)>.02:
        raise ValueError('Разметка относится к другому изображению: пиксели вне линии не совпадают.')
    project=Project.open(raw_path,length_um=length_um);project.orientation=orientation
    if bottom is not None:project.bottom=bottom
    frame=project.frame;roi=frame.image(project.gray[:project.bottom]);barrier=frame.image(red[:project.bottom])
    rows=np.flatnonzero(barrier.any(axis=1))
    if not len(rows):raise ValueError('Красная линия не найдена в области анализа.')
    edge_gap=max(8,round(len(barrier)*.007))
    extended=0
    for start,stop,source_row in [(0,int(rows[0]),int(rows[0])),(int(rows[-1])+1,len(barrier),int(rows[-1]))]:
        if 0<stop-start<=edge_gap:
            columns=np.flatnonzero(barrier[source_row]);barrier[start:stop,columns]=True;extended+=stop-start
    from segmentation import detect_surface
    surface,_=detect_surface(roi,len(roi))
    components,_=ndi.label(~barrier)
    left=components[:,0];left=left[left!=0]
    if not len(left):raise ValueError('Разметка закрыла внутренний край изображения.')
    ident=int(np.bincount(left).argmax());fine=components==ident
    if np.mean(fine[:,-1])>.05:
        raise ValueError('Красная линия разорвана: она должна разделять всю ROI от края до края.')
    inner=inner_from_fine_mask(fine)
    project.surface=frame.to_original(surface);project.inner=frame.to_original(inner)
    project.diagnostics={'boundary_representation':'polyline','segmentation_backend':'annotation',
                         'segmentation_reliable':False,'annotation_sha256':sha256(marked_path),
                         'annotation_edge_extension_px':extended,
                         'annotation_path':str(Path(marked_path).resolve())}
    project.warnings=['Импортирована пользовательская разметка; масштаб и границы измерительного проекта ещё не подтверждены.']
    project.manual_edits.append({'kind':'red_annotation_import','source_sha256':sha256(marked_path)})
    project.remeasure()
    if directory is not None:
        save_sample(project,directory,group_id=group_id,annotation_confirmed=True,label_source='user_red_line')
    return project


def split_groups(records: Sequence[dict[str,Any]],fraction: float=.2,seed: int=42) -> tuple[list[int],list[int]]:
    """Разделить целые группы, не допуская утечки кадров/кропов в валидацию."""
    if not 0<fraction<1:raise ValueError('Доля валидации должна лежать между 0 и 1.')
    # Один source_id не может оказаться в разных группах, даже если manifest
    # отредактирован вручную. Одинаковые копии TIFF также нужно объединять.
    sources: dict[str,str]={};pixels: dict[str,str]={}
    for r in records:
        source=r['source_id'];group=r.get('group_id') or source
        if source in sources and sources[source]!=group:raise ValueError('Один исходник назначен разным группам.')
        if r.get('pixel_id') in pixels and pixels[r['pixel_id']]!=group:
            raise ValueError('Копии/повороты одного кадра назначены разным группам; задайте общий group_id.')
        if r.get('pixel_id'):pixels[r['pixel_id']]=group
        sources[source]=group
    groups=sorted(set(sources.values()))
    if len(groups)<2:return list(range(len(records))),[]
    rng=np.random.default_rng(seed);rng.shuffle(groups)
    held=set(groups[:max(1,min(len(groups)-1,round(len(groups)*fraction)))])
    return ([i for i,r in enumerate(records) if sources[r['source_id']] not in held],
            [i for i,r in enumerate(records) if sources[r['source_id']] in held])
