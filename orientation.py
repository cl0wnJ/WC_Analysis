"""Ориентация по содержимому; точные повороты сетки без интерполяции.

Служебная полоса обрезается в исходных координатах ДО поиска фона.
Канонический вид имеет внешний фон справа и служит только сегментации.
"""
from __future__ import annotations
from dataclasses import dataclass
from numpy.typing import ArrayLike,NDArray
from typing import Any
import cv2
import numpy as np
from scipy import ndimage as ndi

SIDES = ('RIGHT', 'LEFT', 'TOP', 'BOTTOM')
SIDE_LABELS = {'AUTO':'Автоматически', 'RIGHT':'Справа', 'LEFT':'Слева',
               'TOP':'Сверху', 'BOTTOM':'Снизу'}
_ROTATIONS = {'RIGHT':0, 'LEFT':2, 'TOP':3, 'BOTTOM':1}


@dataclass(frozen=True)
class Frame:
    """Координаты (x,y) относительно обрезанного исходного кадра."""
    shape: tuple[int,int]
    side: str

    def __post_init__(self) -> None:
        """Запретить преобразование при неизвестной стороне внешнего фона."""
        if self.side not in SIDES:raise ValueError('Неизвестная ориентация поверхности.')

    @property
    def turns(self) -> int:
        """Число точных поворотов сетки против часовой стрелки."""
        return _ROTATIONS[self.side]

    @property
    def canonical_shape(self) -> tuple[int,int]:
        """Размер ROI после перестановки осей, без изменения шага пикселей."""
        return self.shape[::-1] if self.turns%2 else self.shape

    def image(self,array: NDArray) -> NDArray:
        """Повернуть массив без интерполяции яркости и без потери пикселей."""
        if tuple(array.shape[:2])!=tuple(self.shape):raise ValueError('Размер кадра не совпадает с преобразованием.')
        return np.ascontiguousarray(np.rot90(array,self.turns))

    def to_canonical(self,points: ArrayLike) -> NDArray[np.float64]:
        """Перенести исходные xy в вид с внешней областью справа."""
        p=np.asarray(points,float).reshape(-1,2);x,y=p.T;h,w=self.shape
        if self.turns==0:return p.copy()
        if self.turns==1:return np.column_stack((y,w-1-x))
        if self.turns==2:return np.column_stack((w-1-x,h-1-y))
        return np.column_stack((h-1-y,x))

    def to_original(self,points: ArrayLike) -> NDArray[np.float64]:
        """Обратить поворот; все сохраняемые контуры относятся к оригиналу."""
        p=np.asarray(points,float).reshape(-1,2);u,v=p.T;h,w=self.shape
        if self.turns==0:return p.copy()
        if self.turns==1:return np.column_stack((w-1-v,u))
        if self.turns==2:return np.column_stack((w-1-u,h-1-v))
        return np.column_stack((v,h-1-u))


@dataclass
class OrientationResult:
    """Выбранная сторона и четыре оценки; None сохраняет неоднозначность."""
    side: str | None
    scores: dict[str,float]
    threshold: float
    warning: str = ''


def detect_orientation(gray: NDArray,bottom: int|None=None,valid: NDArray|None=None) -> OrientationResult:
    """Сопоставление тёмных краевых компонент по четырём направлениям.

    Покрытие края недостаточно: проверяются площадь, глубина фона, наличие
    светлого образца перед ним, непрерывность и протяжённость поверхности.
    Тонкая чёрная служебная полоса не даёт достаточной глубины. При близких
    оценках возвращается None, а не произвольное направление.
    """
    h,w=gray.shape;bottom=int(.88*h) if bottom is None else int(bottom)
    if not 32<=bottom<=h:raise ValueError('Некорректная область поиска ориентации.')
    roi=np.asarray(gray[:bottom],float)
    u8=np.rint(np.clip(roi,0,1)*255).astype('uint8')
    otsu,_=cv2.threshold(u8,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    threshold=float(np.clip(otsu*.45,12,70))
    mask=u8<=threshold
    if valid is not None:mask &= np.asarray(valid,bool)[:bottom]
    labels,_=ndi.label(mask)
    scores={};details={}
    for side in SIDES:
        frame=Frame(roi.shape,side);lab=frame.image(labels);im=frame.image(u8)
        ch,cw=im.shape;ids=np.unique(lab[:,-1]);ids=ids[ids!=0]
        best=0.;detail={}
        for ident in ids:
            component=lab==ident
            edge=component[:,-1]
            coverage=float(edge.mean())
            if coverage<.35:continue
            x=np.argmax(component,axis=1)
            rows=np.arange(ch)
            good=edge&(x>max(8,.1*cw))&(x<cw-max(3,.015*cw))
            if good.mean()<.45:continue
            xx=x[good];yy=rows[good]
            # Кромка ограничивает светлый образец, а не изолированную трещину.
            before=im[yy,np.maximum(0,xx-max(6,int(.025*cw)))]
            bright=float(np.mean(before>threshold+12))
            depth=float(np.median((cw-xx)/cw))
            area=float(component.mean())
            roughness=float(np.median(np.abs(np.diff(xx))))/cw if len(xx)>1 else 1
            score=coverage*float(good.mean())*bright*min(1,depth/.065)*min(1,area/.04)/(1+20*roughness)
            if score>best:
                best=score;detail={'edge_coverage':coverage,'depth':depth,'area':area,'bright':bright}
        scores[side]=float(best);details[side]=detail
    ranking=sorted(scores,key=scores.get,reverse=True);first,second=ranking[:2]
    if scores[first]<.28 or scores[first]-scores[second]<.13:
        return OrientationResult(None,scores,threshold,
            'Ориентация неоднозначна или внешний фон не виден в ROI. Выберите сторону вручную; проверьте отсечение служебной полосы.')
    return OrientationResult(first,scores,threshold)


def validate_layer(surface: ArrayLike,inner: ArrayLike,shape: tuple[int,int],side: str) -> None:
    """Контуры в ROI; G должна лежать внутри образца по отношению к S."""
    frame=Frame(shape,side)
    s=frame.to_canonical(surface);g=frame.to_canonical(inner)
    for contour in (s,g):
        if len(contour)<2 or not np.isfinite(contour).all():raise ValueError('Недостаточно точек контура.')
        ch,cw=frame.canonical_shape
        if np.any((contour[:,0]<-.5)|(contour[:,0]>cw-.5)|(contour[:,1]<-.5)|(contour[:,1]>ch-.5)):
            raise ValueError('Контур выходит за область анализа.')
    s=s[np.argsort(s[:,1])]
    if np.any(g[:,1]<s[0,1]-1e-7) or np.any(g[:,1]>s[-1,1]+1e-7):
        raise ValueError('Поверхность не покрывает внутреннюю границу по продольной координате.')
    if np.any(g[:,0]>=np.interp(g[:,1],s[:,1],s[:,0])-1e-6):
        raise ValueError('Внутренняя граница находится вне образца или пересекает поверхность. Проверьте сторону и контуры.')


def edit_contour(existing: ArrayLike,points: ArrayLike,frame: Frame) -> NDArray[np.float64]:
    """Локальная правка графика в продольной координате выбранной стороны."""
    p=frame.to_canonical(points);p=p[np.argsort(p[:,1])]
    yy,idx=np.unique(p[:,1],return_index=True);xx=p[idx,0]
    if len(yy)<2:raise ValueError('Укажите точки вдоль поверхности: разные y для RIGHT/LEFT, разные x для TOP/BOTTOM.')
    grid=np.arange(frame.canonical_shape[0],dtype=float)
    if len(existing)>1:
        old=frame.to_canonical(existing);old=old[np.argsort(old[:,1])]
        x=np.interp(grid,old[:,1],old[:,0]);patch=(grid>=yy[0])&(grid<=yy[-1])
        x[patch]=np.interp(grid[patch],yy,xx)
    else:
        if yy[0]>10 or yy[-1]<grid[-1]-10:raise ValueError('Новый контур должен покрывать оба продольных края ROI.')
        x=np.interp(grid,yy,xx)
    return frame.to_original(np.column_stack((x,grid)))
