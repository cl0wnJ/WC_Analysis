"""Геометрия расстояний в координатах (x,y), без горизонтальных приближений."""
from __future__ import annotations
from typing import TypedDict
import numpy as np
from numpy.typing import ArrayLike, NDArray


class Measurement(TypedDict):
    """Один локальный отрезок P∈G, Q∈S; длины и дуги пока выражены в px."""
    p_x: float
    p_y: float
    q_x: float
    q_y: float
    distance_px: float
    surface_arc_px: float
    inner_arc_px: float
    method: str
    endpoint: bool


def _polyline(points: ArrayLike) -> NDArray[np.float64]:
    """Проверить полилинию и удалить соседние вершины нулевого отрезка."""
    a=np.asarray(points,float)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all():
        raise ValueError("Контур должен содержать минимум две конечные точки (x,y).")
    a=a[np.r_[True,np.linalg.norm(np.diff(a,axis=0),axis=1)>1e-10]]
    if len(a)<2:raise ValueError("Контур имеет нулевую длину.")
    return a


def polyline_arc(points: ArrayLike) -> NDArray[np.float64]:
    """Накопленная длина дуги для вершин (соседние дубликаты удаляются)."""
    a=_polyline(points)
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]


def _at(a: NDArray[np.float64],arc: NDArray[np.float64],s: ArrayLike) -> NDArray[np.float64]:
    """Интерполировать точки по длине дуги, сохраняя геометрию отрезков."""
    return np.column_stack([np.interp(np.atleast_1d(s),arc,a[:,i]) for i in range(2)])


def resample_polyline(points: ArrayLike,step: float) -> tuple[NDArray[np.float64],NDArray[np.float64]]:
    """Равномерная выборка по длине дуги; возвращает (точки, длины дуги).

    Последняя вершина включается только при попадании на сетку шага.
    """
    if not np.isfinite(step) or step<=0:raise ValueError("Шаг должен быть положительным.")
    a=_polyline(points);arc=polyline_arc(a)
    if arc[-1]/step>1_000_000:raise ValueError("Слишком малый шаг: более миллиона измерений.")
    sample=np.arange(0,arc[-1]+1e-9,step)
    return _at(a,arc,sample),sample


def project_points(points: ArrayLike,contour: ArrayLike) -> tuple[NDArray[np.float64],NDArray[np.float64],NDArray[np.float64],NDArray[np.bool_]]:
    """Точные ближайшие точки на отрезках; (Q, d, дуга Q, флаг конца).

    При нескольких равных минимумах выбирается первый отрезок по порядку S.
    """
    a=_polyline(contour);p=np.asarray(points,float).reshape(-1,2)
    if not np.isfinite(p).all():raise ValueError("Некорректная точка измерения.")
    v=np.diff(a,axis=0);ll=np.sum(v*v,axis=1);arc=polyline_arc(a)
    qs=[];ds=[];ss=[];ends=[]
    for point in p:
        # t=((P-A)·(B-A))/|B-A|² ограничивается [0,1]: минимум ищется
        # на всём отрезке, а не только среди дискретных вершин S.
        t=np.clip(np.sum((point-a[:-1])*v,axis=1)/ll,0,1)
        candidates=a[:-1]+t[:,None]*v
        dist2=np.sum((point-candidates)**2,axis=1);idx=int(np.argmin(dist2))
        s=arc[idx]+t[idx]*np.sqrt(ll[idx])
        qs.append(candidates[idx]);ds.append(np.sqrt(dist2[idx]));ss.append(s)
        ends.append(s<1e-8 or arc[-1]-s<1e-8)
    return np.asarray(qs).reshape(-1,2),np.asarray(ds),np.asarray(ss),np.asarray(ends,bool)


def _cross(a: NDArray[np.float64],b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Ориентированная площадь параллелограмма в двумерной геометрии."""
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _check_nonintersecting(s: NDArray[np.float64],g: NDArray[np.float64]) -> None:
    """Пересекающиеся или касающиеся контуры не задают положительный слой."""
    b=g[:-1];v=np.diff(g,axis=0)
    for a,u in zip(s[:-1],np.diff(s,axis=0)):
        den=_cross(u,v);ok=np.abs(den)>1e-10
        t=np.zeros_like(den);z=np.zeros_like(den)
        np.divide(_cross(b-a,v),den,out=t,where=ok)
        np.divide(_cross(b-a,u),den,out=z,where=ok)
        if np.any(ok&(t>=-1e-9)&(t<=1+1e-9)&(z>=-1e-9)&(z<=1+1e-9)):
            raise ValueError("Контуры пересекаются: толщина слоя не определена однозначно.")
        parallel=~ok & (np.abs(_cross(b-a,u))<1e-9)
        if np.any(parallel):
            pp=(b-a)@u/(u@u);qq=(b+v-a)@u/(u@u)
            if np.any(parallel & (np.maximum(pp,qq)>=0)&(np.minimum(pp,qq)<=1)):
                raise ValueError("Контуры касаются или совпадают.")


def _excluded(p: NDArray[np.float64],q: NDArray[np.float64],mask: NDArray[np.bool_]|None) -> bool:
    """Проверить весь измерительный отрезок на пересечение запрещённых ячеек."""
    if mask is None:return False
    # Точное разбиение отрезка границами пиксельных ячеек (центры целые).
    delta=q-p;cuts=[0.,1.]
    for axis in (0,1):
        if abs(delta[axis])<1e-12:continue
        low,high=sorted((p[axis],q[axis]))
        grid=np.arange(np.ceil(low-.5),np.floor(high-.5)+1)+.5
        cuts.extend(((grid-p[axis])/delta[axis]).tolist())
    cuts=np.unique(np.clip(cuts,0,1));mid=(cuts[:-1]+cuts[1:])/2
    pts=p+np.r_[cuts,mid][:,None]*delta
    indices=np.floor(pts+.5).astype(int)
    h,w=mask.shape
    if np.any((indices[:,0]<0)|(indices[:,0]>=w)|(indices[:,1]<0)|(indices[:,1]>=h)):
        return True
    return bool(np.any(mask[indices[:,1],indices[:,0]]))


def check_simple_polyline(points: ArrayLike) -> None:
    """Свободная G может изгибаться назад, но не должна пересекать саму себя."""
    contour=_polyline(points)
    for index in range(len(contour)-3):
        try:_check_nonintersecting(contour[index:index+2],contour[index+2:])
        except ValueError as exc:raise ValueError('Внутренняя граница имеет самопересечение.') from exc


def endpoint_is_excluded(point: ArrayLike,mask: NDArray[np.bool_]|None) -> bool:
    """Надпись скрывает конец P/Q, но не отменяет длину через середину отрезка."""
    if mask is None:return False
    p=np.asarray(point,float);h,w=mask.shape
    x0,y0=np.ceil(p-.5-1e-10).astype(int);x1,y1=np.floor(p+.5+1e-10).astype(int)
    # На границе ячеек учитываются обе соседние клетки. Иначе округление
    # ровно половинной координаты меняло бы результат после поворота.
    return bool(x0<0 or x1>=w or y0<0 or y1>=h or mask[y0:y1+1,x0:x1+1].any())


def measure(surface: ArrayLike,inner: ArrayLike,step: float=20.0,method: str='euclidean',
            exclusion_mask: ArrayLike|None=None,normal_window: float=15.0,*,endpoint_mask: ArrayLike|None=None) -> list[Measurement]:
    """Локальная толщина: G→S минимум либо S→G первое пересечение нормали.

    exclusion_mask=True означает запрещённые пиксели. Отклоняется весь отрезок.
    Для нормали касательная — секущая в окрестности длины normal_window по S.
    Контуры не продолжаются за пределы поля зрения.
    """
    s=_polyline(surface);g=_polyline(inner)
    if method not in ('euclidean','normal'):raise ValueError("Неизвестный метод измерения.")
    if not np.isfinite(step) or step<=0:raise ValueError("Шаг должен быть положительным.")
    if not np.isfinite(normal_window) or normal_window<=0:raise ValueError("Окно нормали должно быть положительным.")
    mask=None if exclusion_mask is None else np.asarray(exclusion_mask,bool)
    if mask is not None and mask.ndim!=2:raise ValueError("Маска должна быть двумерной.")
    ends_mask=None if endpoint_mask is None else np.asarray(endpoint_mask,bool)
    if ends_mask is not None and ends_mask.ndim!=2:raise ValueError('Маска концов должна быть двумерной.')
    _check_nonintersecting(s,g)
    result=[];sa=polyline_arc(s);ga=polyline_arc(g)
    if method=='euclidean':
        pp,ip=resample_polyline(g,step)
        qq,dd,sp,ep=project_points(pp,s)
        iterator=zip(pp,qq,dd,sp,ip,ep)
    else:
        qq,sp=resample_polyline(s,step)
        near,_,_,_=project_points(qq,g)
        tangent=_at(s,sa,np.minimum(sa[-1],sp+normal_window/2))-_at(s,sa,np.maximum(0,sp-normal_window/2))
        norm=np.linalg.norm(tangent,axis=1)
        normals=np.column_stack((-tangent[:,1],tangent[:,0]))/np.maximum(norm[:,None],1e-12)
        normals[np.sum(normals*(near-qq),axis=1)<0]*=-1
        v=np.diff(g,axis=0);pairs=[]
        for q,n,sarc,tn in zip(qq,normals,sp,norm):
            if tn<1e-10:continue
            den=_cross(n,v);ok=np.abs(den)>1e-10
            t=np.full(len(v),np.inf);u=np.full(len(v),np.inf)
            np.divide(_cross(g[:-1]-q,v),den,out=t,where=ok)
            np.divide(_cross(g[:-1]-q,n),den,out=u,where=ok)
            good=ok&(t>1e-9)&(u>=-1e-9)&(u<=1+1e-9)
            if not good.any():continue
            index=int(np.argmin(np.where(good,t,np.inf)))
            p=g[index]+np.clip(u[index],0,1)*v[index]
            iarc=ga[index]+np.clip(u[index],0,1)*np.linalg.norm(v[index])
            pairs.append((p,q,float(np.linalg.norm(p-q)),sarc,iarc,sarc<1e-8 or sa[-1]-sarc<1e-8))
        iterator=pairs
    for p,q,d,sarc,iarc,endpoint in iterator:
        if d<=1e-9 or _excluded(p,q,mask) or endpoint_is_excluded(p,ends_mask) or endpoint_is_excluded(q,ends_mask):continue
        result.append(dict(p_x=float(p[0]),p_y=float(p[1]),q_x=float(q[0]),q_y=float(q[1]),
                           distance_px=float(d),surface_arc_px=float(sarc),inner_arc_px=float(iarc),
                           method=method,endpoint=bool(endpoint)))
    return result
