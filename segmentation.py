"""Предварительная текстурная граница WC; обязательна проверка оператором.

Контуры здесь представлены графиками x(y). Складки, нависающая поверхность
и несколько слоёв требуют другой модели, а не автоматической экстраполяции.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from numpy.typing import ArrayLike,NDArray
from typing import Any
import cv2
import numpy as np
from scipy import ndimage as ndi
from image_processing import as_uint8
from orientation import Frame, detect_orientation, validate_layer


@dataclass
class SegmentationResult:
    """Предварительные контуры и диагностические признаки текстурного поиска."""
    surface: np.ndarray
    inner: np.ndarray
    confidence: float
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str,Any] = field(default_factory=dict)


def detect_surface(gray: NDArray,bottom: int) -> tuple[NDArray[np.float64],float]:
    """Внешний фон — тёмная компонента, связанная с правым краем."""
    img = as_uint8(gray[:bottom])
    edge = img[:, -max(4, img.shape[1]//80):]
    threshold = float(np.clip(np.percentile(edge, 90) + 12, 12, 65))
    labels, _ = ndi.label(img <= threshold)
    ids, counts = np.unique(labels[:, -1], return_counts=True)
    ids = ids[ids != 0]
    if len(ids) == 0:
        raise ValueError("Тёмный фон справа не найден. Задайте поверхность вручную.")
    ident = max(ids, key=lambda i: np.count_nonzero(labels[:, -1] == i))
    # Связность сама по себе захватывает трещины, открытые на поверхность.
    # Открытие удаляет узкие тёмные ответвления, не объявляя их кромкой.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    bulk=cv2.morphologyEx((labels==ident).astype('uint8'),cv2.MORPH_OPEN,kernel,
                         borderType=cv2.BORDER_REPLICATE)
    clean_labels,_=ndi.label(bulk)
    edge_ids=np.unique(clean_labels[:,-1]);edge_ids=edge_ids[edge_ids!=0]
    if not len(edge_ids):raise ValueError('Внешний фон слишком узок или неоднозначен. Задайте поверхность вручную.')
    clean_id=max(edge_ids,key=lambda i:np.count_nonzero(clean_labels[:,-1]==i))
    background = ndi.binary_fill_holes(clean_labels==clean_id)
    good = background.any(axis=1)
    xs = np.argmax(background, axis=1).astype(float)
    good &= (xs > .15*img.shape[1]) & (xs < img.shape[1]-3)
    if good.mean() < .8:
        raise ValueError("Фон справа неоднозначен: задайте поверхность вручную.")
    yy = np.arange(bottom)
    xs = np.interp(yy, yy[good], xs[good]) - .5
    xs = ndi.gaussian_filter1d(ndi.median_filter(xs, size=9), 1.5)
    return np.column_stack((xs, yy)), threshold


def texture_features(gray: NDArray,surface: NDArray,valid: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Подавление пор, двусторонний фильтр, мелко- и среднемасштабная энергия.

    Поры не сегментируются как зёрна. Маска дефектов исключена из усреднений.
    Пространственные окна означают разрешение границы, а не размер зерна.
    """
    h, w = gray.shape
    sx = np.interp(np.arange(h), surface[:,1], surface[:,0])
    sample = np.arange(w)[None,:] < sx[:,None]-3
    sample &= valid
    u8 = as_uint8(gray)
    pore = (u8 < 45) & sample
    pore = cv2.dilate(pore.astype(np.uint8), np.ones((3,3),np.uint8))
    cleaned = cv2.inpaint(u8, pore, 5, cv2.INPAINT_TELEA)
    smooth = cv2.bilateralFilter(cleaned, 5, 18, 3).astype(float)/255
    fine = smooth - ndi.gaussian_filter(smooth, 2)
    mid = ndi.gaussian_filter(smooth, 2) - ndi.gaussian_filter(smooth, 7)
    weight = sample.astype(float)
    def energy(a: NDArray,sigma: tuple[int,int]) -> NDArray[np.float64]:
        """Взвешенная RMS-энергия полосы: sqrt(Gσ*(a²w)/(Gσ*w))."""
        den = ndi.gaussian_filter(weight, sigma)
        num = ndi.gaussian_filter(a*a*weight, sigma)
        return np.sqrt(num / np.maximum(den, 1e-6))
    f1, f2 = energy(fine, (12,10)), energy(mid, (12,10))
    # Линейная энергия сохраняет положение ступени после симметричного
    # усреднения. log(sqrt(E)) смещал максимум контраста на синтетике.
    # Нормировка по среднему масштабу глобальна: локальный знаменатель
    # иначе сам создавал бы сдвиг границы.
    reference = float(np.median(f2[sample]**2)) if sample.any() else 1e-4
    feature = f1**2/max(reference,1e-4)
    return feature


def _anchor_curve(points: ArrayLike,yy: ArrayLike) -> NDArray[np.float64]:
    """Интерполировать ориентир, усреднив точки с одинаковой ординатой."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Укажите минимум две точки границы сверху вниз.")
    p = p[np.argsort(p[:,1])]
    ys, inv = np.unique(p[:,1], return_inverse=True)
    if len(ys) < 2:
        raise ValueError("Точки должны иметь разные координаты y.")
    xs = np.bincount(inv, weights=p[:,0])/np.bincount(inv)
    return np.interp(yy, ys, xs)


def _segment_right(gray: NDArray,bottom: int|None=None,sensitivity: float=1.0,
                   anchors: ArrayLike|None=None,surface: ArrayLike|None=None,
                   valid: NDArray|None=None) -> SegmentationResult:
    """Динамическое программирование по контрасту текстур слева/справа.

    Пользовательские точки ограничивают поиск коридором ±60/sensitivity px;
    алгоритм не способен доказать физическую природу текстурного перехода.
    """
    h, w = gray.shape
    bottom = int(bottom if bottom is not None else .88*h)
    if not 32 <= bottom <= h or not .25 <= sensitivity <= 4:
        raise ValueError("Некорректные область анализа или чувствительность.")
    valid = np.ones_like(gray, bool) if valid is None else np.asarray(valid, bool)
    if valid.shape != gray.shape:
        raise ValueError("Маска не соответствует изображению.")
    threshold = None
    if surface is None:
        surface, threshold = detect_surface(gray, bottom)
    else:
        surface = np.asarray(surface, float)
        _anchor_curve(surface, np.arange(bottom))  # проверка
        surface = np.column_stack((_anchor_curve(surface,np.arange(bottom)),np.arange(bottom)))
    feature = texture_features(gray[:bottom], surface, valid[:bottom])
    # Две стороны перехода: окна по 48 px с промежутком 8 px.
    radius = max(16, round(w* .0375))
    filt = ndi.uniform_filter1d(feature, radius, axis=1, mode="nearest")
    xx = np.arange(w)
    left = filt[:, np.clip(xx-radius//2-4,0,w-1)]
    right = filt[:, np.clip(xx+radius//2+4,0,w-1)]
    contrast = ndi.gaussian_filter(left-right, (14,5))
    yy = np.arange(0, bottom, 4)
    gx = np.arange(max(8,int(.12*w)), w-8, 4)
    score = contrast[np.ix_(yy,gx)]
    med, spread = np.median(score), np.percentile(score,90)-np.percentile(score,10)
    score = (score-med)/max(spread,1e-5)
    sx = np.interp(yy,surface[:,1],surface[:,0])
    allowed = gx[None,:] < sx[:,None]-max(24,w*.025)
    allowed &= gx[None,:] > sx[:,None]-w*.7
    guided = anchors is not None and len(anchors)>=2
    if guided:
        prior = _anchor_curve(anchors, yy)
        corridor = 60/sensitivity
        allowed &= np.abs(gx[None,:]-prior[:,None]) <= corridor
        score -= .75*((gx[None,:]-prior[:,None])/corridor)**2
    # На дефектах нет текстурной информации: путь определяется соседними строками.
    eligible = valid[np.ix_(yy,gx)]
    score = np.where(eligible,score,0)
    cost = np.where(allowed, -score, 1e8)
    if np.any(~allowed.any(axis=1)):
        raise ValueError("Ориентир вне образца или коридор не пересекает область поиска.")
    back = np.zeros(cost.shape,np.int32)
    dp = cost[0].copy()
    jump = 4
    # Минимизируется сумма -контраст + λ(Δx)² по строкам сетки.
    # Обратный проход восстанавливает один непрерывный путь, поэтому поры
    # не превращаются в набор независимо измеряемых «границ зёрен».
    for row in range(1,len(yy)):
        candidates = np.full((2*jump+1,len(gx)),1e12)
        for j,delta in enumerate(range(-jump,jump+1)):
            dst = np.arange(len(gx)); src = dst+delta
            ok = (src>=0)&(src<len(gx))
            candidates[j,ok] = dp[src[ok]] + (.10/sensitivity)*delta**2
        choice = np.argmin(candidates,axis=0)
        back[row] = np.arange(len(gx)) + choice-jump
        dp = cost[row] + np.min(candidates,axis=0)
    path = np.empty(len(yy),int); path[-1] = np.argmin(dp)
    for row in range(len(yy)-1,0,-1):
        path[row-1] = back[row,path[row]]
    if np.any(~allowed[np.arange(len(yy)),path]):
        raise ValueError("Невозможно построить непрерывный контур в выбранном коридоре.")
    xs = ndi.gaussian_filter1d(gx[path].astype(float),1.2)
    inner = np.column_stack((np.interp(np.arange(bottom),yy,xs),np.arange(bottom)))
    signal = contrast[yy,gx[path]]
    confidence = float(np.clip(np.median(signal)/.08,0,1))
    widths=sx-gx[path]
    pinned=float(np.mean(widths<max(24,w*.025)+radius))
    reliable=bool(confidence>=.5 and pinned<=.25)
    warnings = ["ПРЕДВАРИТЕЛЬНАЯ граница: требуется визуальная проверка оператором.",
                "Текстура характеризует переход структуры, но не доказывает размер отдельных зёрен."]
    if confidence < .5:
        warnings.append("Слабый текстурный переход: задайте ориентир внутренней границы мышью.")
    if not guided:
        warnings.append("Автопоиск может выбрать другой текстурный переход. Проверьте весь контур.")
    if pinned>.25:
        warnings.append('Граница ненадёжна: значительная часть пути прижата к зоне поверхности. Возможен выбор перехода образец–фон вместо перехода размеров зёрен. Задайте ориентир или исправьте G.')
    return SegmentationResult(surface, inner, confidence, warnings,
                              {"surface_threshold_8bit":threshold,"texture_window_px":radius,
                               "surface_opening_kernel_px":9 if threshold is not None else None,
                               "guided":guided,"median_texture_contrast":float(np.median(signal)),
                               "near_surface_fraction":pinned,"segmentation_reliable":reliable})


def segment(gray: NDArray,bottom: int|None=None,sensitivity: float=1.,
            anchors: ArrayLike|None=None,surface: ArrayLike|None=None,
            valid: NDArray|None=None,orientation: str='RIGHT') -> SegmentationResult:
    """Единая обёртка прежней сегментации для четырёх сторон.

    Обрезка подписей всегда в исходном кадре; поворот кратен 90° и не
    интерполирует пиксели. Все входные и выходные контуры — исходные xy.
    Прежний вызов без orientation сохраняет поведение RIGHT.
    """
    h,w=gray.shape;bottom=int(.88*h) if bottom is None else int(bottom)
    if not 32<=bottom<=h:raise ValueError('Некорректная ROI.')
    side=orientation.upper()
    detected=None
    if side=='AUTO':
        detected=detect_orientation(gray,bottom,valid)
        if detected.side is None:raise ValueError(detected.warning)
        side=detected.side
    frame=Frame((bottom,w),side)
    roi=frame.image(gray[:bottom])
    mask=frame.image(valid[:bottom]) if valid is not None else np.ones_like(roi,bool)
    guide=frame.to_canonical(anchors) if anchors is not None and len(anchors) else None
    s=frame.to_canonical(surface) if surface is not None and len(surface) else None
    result=_segment_right(roi,len(roi),sensitivity,guide,s,mask)
    result.surface=frame.to_original(result.surface)
    result.inner=frame.to_original(result.inner)
    validate_layer(result.surface,result.inner,(bottom,w),side)
    result.diagnostics.update(orientation=side,canonical_turns_ccw=frame.turns,
                              roi_shape_original=[bottom,w],coordinate_system='original_xy')
    if detected is not None:result.diagnostics['orientation_scores']=detected.scores
    return result
