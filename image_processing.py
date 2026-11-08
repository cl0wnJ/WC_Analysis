"""Загрузка SEM без изменения исходника, маска анализа и калибровка."""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import cv2
import numpy as np
import tifffile
from numpy.typing import NDArray
from typing import Any


@dataclass
class Calibration:
    """Индивидуальная линейка: физический номинал и пиксельная длина раздельны.

    confirmed — полная ручная проверка. nominal_confirmed подтверждает только
    надпись (например, 50 мкм); надёжные автоматические концы позволяют после
    автопроверки показывать предварительные физические значения без подмены
    ручного подтверждения.
    """
    points: list[list[float]]
    length_um: float | None = 10.0
    source: str = "manual"
    confirmed: bool = False
    nominal_confirmed: bool = False
    detection_reliable: bool = False

    def set_nominal(self,length_um: float|None) -> bool:
        """Изменить физическую подпись, сохранив концы и отменив старый масштаб."""
        if length_um is not None and (not np.isfinite(length_um) or length_um<=0):
            raise ValueError('Номинал должен быть положительным или неизвестным.')
        if self.length_um==length_um:return False
        # Ранее проверенные вручную концы остаются надёжными, но новая
        # физическая длина требует отдельного подтверждения.
        self.detection_reliable=bool(self.detection_reliable or self.confirmed)
        self.length_um=length_um;self.confirmed=False;self.nominal_confirmed=False
        return True

    @property
    def length_px(self) -> float:
        """Евклидова длина между двумя концами в исходных пикселях."""
        p = np.asarray(self.points, float)
        if p.shape != (2, 2) or not np.isfinite(p).all():
            raise ValueError("Нужны две конечные точки масштабной линейки.")
        length = float(np.linalg.norm(p[1] - p[0]))
        if length <= 0:
            raise ValueError("Длина линейки должна быть положительной.")
        return length

    @property
    def um_per_px(self) -> float:
        """Вычислить k=l/L в мкм/px; отсутствие номинала является ошибкой."""
        length = self.length_px
        if self.length_um is None or not np.isfinite(self.length_um) or self.length_um <= 0:
            raise ValueError("Длина линейки должна быть положительной.")
        return self.length_um / length

    @property
    def usable_um_per_px(self) -> float | None:
        """Дать кандидат для автопроверки только при явном согласии с номиналом."""
        if self.confirmed or (self.nominal_confirmed and self.detection_reliable):
            return self.um_per_px
        return None

    def to_dict(self) -> dict[str,Any]:
        """Сохранить исходные данные и независимые признаки подтверждения."""
        return {**asdict(self), "length_px":self.length_px,
                "um_per_px": self.um_per_px if self.length_um is not None else None}


def sha256(path: str|Path) -> str:
    """Потоковый SHA-256 связывает проект с неизменённым исходным файлом."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_image(path: str|Path) -> tuple[NDArray,NDArray[np.float32]]:
    """Возвращает исходные данные и float32 [0,1] той же ширины/высоты.

    Контраст для обработки нормируется, разрядность оригинала не меняется.
    Многостраничные TIFF требуют явного выбора кадра вне этой программы.
    """
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tif:
            if len(tif.pages) != 1:
                raise ValueError("Многостраничный TIFF: сохраните нужный кадр отдельно.")
            raw = tif.asarray()
    else:
        raw = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError("Не удалось прочитать изображение.")
        if raw.ndim == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB if raw.shape[2] == 3 else cv2.COLOR_BGRA2RGBA)
    if raw.ndim == 2:
        gray = raw.astype(np.float32)
    elif raw.ndim == 3 and raw.shape[2] in (3, 4):
        gray = raw[..., :3].astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32)
    else:
        raise ValueError("Поддерживаются двумерные серые и RGB/RGBA изображения.")
    if min(gray.shape) < 64 or not np.isfinite(gray).all():
        raise ValueError("Изображение слишком мало или содержит некорректные значения.")
    lo, hi = np.percentile(gray, [0, 99.9])
    if hi <= lo:
        raise ValueError("Изображение не содержит контраста.")
    return raw, np.clip((gray - lo) / (hi - lo), 0, 1).astype(np.float32)


def as_uint8(gray: NDArray) -> NDArray[np.uint8]:
    """Получить рабочие 8 бит из [0,1], не меняя оригинальный TIFF."""
    return np.rint(np.clip(gray, 0, 1) * 255).astype(np.uint8)


def detect_scale_bar(gray: NDArray,length_um: float|None=None) -> tuple[Calibration|None,str]:
    """Кандидат белой горизонтальной линейки в нижней четверти.

    OCR не выполняется: номинал запрашивается отдельно для каждого снимка. Кандидат требует
    визуального подтверждения. При неоднозначности масштаб не назначается.
    """
    h, w = gray.shape
    white = (gray > .94).astype(np.uint8)
    white[:int(.75 * h)] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    candidates = []
    for x, y, bw, bh, area in stats[1:]:
        if 25 <= bw <= .4 * w and 2 <= bh <= 15 and bw / bh >= 8 and area / (bw * bh) > .65:
            candidates.append((x, y, bw, bh))
    if len(candidates) != 1:
        return None, f"Найдено кандидатов линейки: {len(candidates)}. Укажите две точки вручную."
    x, y, bw, bh = map(int, candidates[0])
    cal = Calibration([[x, y + (bh-1)/2], [x+bw-1, y+(bh-1)/2]], length_um, "auto", False,
                      detection_reliable=True)
    return cal, "Кандидат линейки найден. Укажите физическую длину и проверьте концы; масштаб пока не подтверждён."


def analysis_mask(shape: tuple[int,int],bottom: int,rectangles: Sequence[Sequence[float]]=()) -> NDArray[np.bool_]:
    """ROI без нижних подписей и ручных исключений; True разрешает анализ."""
    h, w = shape
    if not 1 < bottom <= h:
        raise ValueError("Нижняя граница области анализа вне изображения.")
    valid = np.ones((h, w), bool)
    valid[int(bottom):] = False
    for rect in rectangles:
        x0, y0, x1, y1 = rect
        x0, x1 = sorted((int(np.floor(x0)), int(np.ceil(x1))))
        y0, y1 = sorted((int(np.floor(y0)), int(np.ceil(y1))))
        valid[max(0,y0):min(h,y1+1), max(0,x0):min(w,x1+1)] = False
    return valid


def detect_service_marks(gray: NDArray) -> list[list[int]]:
    """Маски букв и линейки вместо удаления всей нижней полосы SEM.

    Белые насыщенные штрихи ищутся только в нижней четверти. Крупные
    светлые зёрна отклоняются по форме; текст подтверждается соседними
    компонентами с общей базовой строкой. Закрытые буквами пиксели не
    восстанавливаются для измерений: inpainting допустим только для признаков.
    """
    h,w=gray.shape;white=(gray>=.965).astype(np.uint8);white[:int(.75*h)]=0
    _,_,stats,_=cv2.connectedComponentsWithStats(white,8)
    candidates=[];bars=[]
    for x,y,bw,bh,area in stats[1:]:
        x,y,bw,bh,area=map(int,(x,y,bw,bh,area))
        if 25<=bw<=.4*w and 2<=bh<=15 and bw/bh>=8 and area/(bw*bh)>.65:
            bars.append([x,y,x+bw-1,y+bh-1]);continue
        if 3<=bw<=.10*w and 8<=bh<=.085*h and area>=15 and area/(bw*bh)<.90:
            candidates.append([x,y,x+bw-1,y+bh-1])
    boxes=list(bars)
    for box in candidates:
        x0,y0,x1,y1=box;cy=(y0+y1)/2;bh=y1-y0+1
        neighbors=[b for b in candidates if abs((b[1]+b[3])/2-cy)<max(8,bh*.35)
                   and abs((b[3]-b[1]+1)-bh)<max(10,bh*.45)]
        if len(neighbors)>=3:boxes.append(box)
    return [[max(0,x0-3),max(0,y0-3),min(w-1,x1+3),min(h-1,y1+3)] for x0,y0,x1,y1 in boxes]


def suggest_analysis_extent(gray: NDArray,marks: Sequence[Sequence[int]]|None=None) -> int:
    """Сохранить всю видимую структуру; отсечь только сплошной чёрный хвост.

    Подписи поверх материала не уменьшают ROI. Если снизу действительно
    имеется пустое поле/чёрная панель, используется первая строка этого
    непрерывного хвоста, а не фиксированные 88% высоты изображения.
    """
    h,w=gray.shape;marks=detect_service_marks(gray) if marks is None else marks
    valid=np.ones((h,w),bool)
    for x0,y0,x1,y1 in marks:valid[y0:y1+1,x0:x1+1]=False
    dark=((gray<.055)&valid).sum(axis=1)/np.maximum(valid.sum(axis=1),1)
    end=h
    while end>max(32,int(.55*h)) and dark[end-1]>.995:end-=1
    # Одиночная тёмная строка не является служебной панелью.
    if h-end<8:return h
    # У нижней поверхности оставляем небольшой участок реального внешнего
    # фона: обрезка ровно перед первой чёрной строкой удалила бы саму S.
    # При боковой поверхности и отдельной нижней панели обрезка допустима.
    from orientation import detect_orientation
    side=detect_orientation(gray,end,valid).side
    return min(h,end+max(12,round(h*.035))) if side in (None,'BOTTOM') else end


def remove_service_marks(gray: NDArray,valid: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Заполнить исключённые штрихи только в рабочем входе алгоритма.

    Маска измерений остаётся запрещающей: восстановленные значения не
    используются как наблюдаемые пиксели и не меняют исходное изображение.
    """
    if np.all(valid):return np.asarray(gray,np.float32)
    cleaned=cv2.inpaint(as_uint8(gray),(~valid).astype(np.uint8),5,cv2.INPAINT_TELEA)
    return cleaned.astype(np.float32)/255
