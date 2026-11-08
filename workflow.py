"""Воспроизводимый проект, экспорт и запуск анализа без GUI."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import importlib.metadata
import json
import platform
import os
from typing import Any
import numpy as np
from numpy.typing import NDArray
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from image_processing import (Calibration,load_image,sha256,detect_scale_bar,analysis_mask,
                              detect_service_marks,suggest_analysis_extent)
from segmentation import segment
from measurements import measure,Measurement
from statistics import summarize,fit_distributions,distribution_parameters,format_distribution_parameters,MODEL_LABELS,SUMMARY_LABELS
from visualization import overlay_figure,histogram_figure,save_figure
from orientation import Frame, detect_orientation, validate_layer, SIDES
from quality_control import (QualityReport, ValidationConfig, evaluate_quality, project_fingerprint,
                             AUTO_PASSED, NEEDS_REVIEW, USER_CONFIRMED)

SCHEMA_VERSION = 2


@dataclass
class Project:
    """Один исходный SEM-кадр, его контуры, независимая калибровка и проверки.

    Геометрия хранится в xy оригинала. Ручные флаги меняются исключительно
    действиями оператора; положительная автопроверка хранится отдельно.
    """
    image_path: str
    image_hash: str
    gray: NDArray[np.float32]
    calibration: Calibration | None = None
    bottom: int = 0
    sensitivity: float = 1.0
    step: float = 20.0
    method: str = "euclidean"
    normal_window: float = 15.0
    rectangles: list[list[float]] = field(default_factory=list)
    anchors: list[list[float]] = field(default_factory=list)
    surface: NDArray[np.float64] = field(default_factory=lambda:np.empty((0,2)))
    inner: NDArray[np.float64] = field(default_factory=lambda:np.empty((0,2)))
    rows: list[Measurement] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str,Any] = field(default_factory=dict)
    boundaries_reviewed: bool = False
    independent: bool = False
    orientation: str = 'AUTO'
    detected_orientation: str | None = None
    footer_limit: int | None = None
    manual_edits: list[dict[str,Any]] = field(default_factory=list)
    scale_length_hint: float | None = None
    quality_report: QualityReport | None = None
    validation_config: ValidationConfig = field(default_factory=ValidationConfig)
    _rotation_cache: dict[str, float] = field(default_factory=dict, repr=False)
    segmentation_backend: str = 'texture'
    model_path: str | None = None
    neural_device: str = 'auto'
    service_rectangles: list[list[int]] = field(default_factory=list)
    exclude_service_marks: bool = True

    @classmethod
    def open(cls,path: str|Path,length_um: float|None=None) -> Project:
        """Прочитать новый кадр, предложить линейку и сторону без подтверждения."""
        if length_um is not None and (not np.isfinite(length_um) or length_um<=0):
            raise ValueError('Номинал линейки должен быть положительным или неизвестным.')
        _,gray = load_image(path)
        cal,msg = detect_scale_bar(gray,length_um)
        service=detect_service_marks(gray);bottom=suggest_analysis_extent(gray,service)
        detected=detect_orientation(gray,bottom)
        warnings=[msg]+([detected.warning] if detected.warning else [])
        return cls(str(Path(path).resolve()),sha256(path),gray,cal,bottom,warnings=warnings,
                   detected_orientation=detected.side,footer_limit=None,
                   diagnostics={'orientation_scores':detected.scores},scale_length_hint=length_um,
                   service_rectangles=service)

    @property
    def k(self) -> float|None:
        """Строгий коэффициент: только полностью подтверждённая калибровка."""
        return self.calibration.um_per_px if self.calibration and self.calibration.confirmed else None

    @property
    def quality_current(self) -> bool:
        """Не использовать отчёт, относящийся к прежним контурам или масштабу."""
        return (self.quality_report is not None and
                self.quality_report.fingerprint == project_fingerprint(self) and
                self.quality_report.config == asdict(self.validation_config))

    @property
    def review_state(self) -> str:
        """Три состояния качества; автоматический успех не подтверждает человека."""
        if self.boundaries_reviewed and self.k is not None and self.rows:
            return USER_CONFIRMED
        if self.quality_current and self.quality_report.passed:
            return AUTO_PASSED
        return NEEDS_REVIEW

    @property
    def display_k(self) -> float | None:
        """Коэффициент просмотра/чернового экспорта после положительной проверки.

        При неподтверждённой надписи, ненайденной линейке или отказе проверки
        автоматический k недоступен. Полное ручное подтверждение сохраняется.
        """
        if self.k is not None:
            return self.k
        if self.quality_current and self.quality_report.passed and self.calibration:
            return self.calibration.usable_um_per_px
        return None

    def check_quality(self, config: ValidationConfig | None = None, *, force: bool = False) -> QualityReport:
        """Выполнить контроль или вернуть актуальный отчёт из кэша."""
        if config is not None:
            self.validation_config = config
        if force or not self.quality_current:
            self.quality_report = evaluate_quality(self, self.validation_config)
        return self.quality_report

    @property
    def resolved_orientation(self) -> str:
        """Выбрать ручную либо установленную по содержимому сторону образца."""
        side=self.detected_orientation if self.orientation=='AUTO' else self.orientation
        if side not in SIDES:raise ValueError('Выберите расположение тёмной области вручную.')
        return side

    @property
    def frame(self) -> Frame:
        """Преобразование только рабочей ROI; служебная полоса не поворачивается."""
        return Frame((self.bottom,self.gray.shape[1]),self.resolved_orientation)

    @property
    def statuses(self) -> list[str]:
        """Сформировать признаки анализа, автоконтроля и ручного подтверждения."""
        result=[]
        if self.rows:result.append('Автоматический анализ выполнен' if self.diagnostics.get('auto_analyzed') else 'Контуры заданы')
        if not self.boundaries_reviewed:
            result.append('Границы не подтверждены пользователем' if self.review_state==AUTO_PASSED else 'Требуется проверка границ')
        if self.k is None:
            result.append('Автоматическая калибровка; ручная проверка не выполнена' if self.display_k is not None else 'Масштаб не подтверждён')
        if self.boundaries_reviewed and self.k is not None:result.append('Результат проверен пользователем')
        result.append(self.review_state)
        return result

    @property
    def status(self) -> str:
        """Текст для графиков: в том числе явно предварительный автоуспех."""
        if self.review_state == USER_CONFIRMED:
            return USER_CONFIRMED
        if self.review_state == AUTO_PASSED:
            return AUTO_PASSED + ' — предварительный результат'
        if self.segmentation_backend=='neural' and not self.boundaries_reviewed:
            return 'НЕЙРОСЕТЬ: требуется проверка результата'
        if not self.boundaries_reviewed and self.diagnostics.get('segmentation_reliable') is False:
            return 'НЕНАДЁЖНАЯ G: требуется ручная коррекция границы'
        if not self.boundaries_reviewed:
            return "ПРЕДВАРИТЕЛЬНО: границы не подтверждены"
        if self.k is None:
            return "Границы проверены; масштаб не подтверждён, единицы px"
        return "Границы и масштаб подтверждены оператором"

    @property
    def valid(self) -> NDArray[np.bool_]:
        """Маска анализа; известная служебная полоса никогда не входит в ROI."""
        if self.footer_limit is not None and self.bottom>self.footer_limit:
            raise ValueError('ROI включает нижнюю служебную полосу. Уменьшите нижнюю границу анализа.')
        rectangles=self.rectangles+(self.service_rectangles if self.exclude_service_marks else [])
        return analysis_mask(self.gray.shape,self.bottom,rectangles)

    def configure_full_structure(self) -> None:
        """Обновить устаревшую обрезку по явному действию «Весь снимок»."""
        self.service_rectangles=detect_service_marks(self.gray)
        self.bottom=suggest_analysis_extent(self.gray,self.service_rectangles)
        self.footer_limit=None
        self.exclude_service_marks=True;self.boundaries_reviewed=False

    def analyze(self,use_surface: bool=False) -> None:
        """Уточнить контуры прежним алгоритмом и автоматически проверить итог."""
        surface=self.surface if use_surface and len(self.surface)>1 else None
        if self.segmentation_backend=='texture':
            result = segment(self.gray,self.bottom,self.sensitivity,self.anchors or None,surface,self.valid,self.orientation)
        elif self.segmentation_backend=='neural':
            if not self.model_path:raise ValueError('Выберите обученную модель *.wcmodel.npz.')
            if self.anchors:raise ValueError('Ориентир G используется в текстурном режиме. Для сети уберите ориентир; после анализа доступна ручная правка.')
            from neural_model import segment_neural
            result=segment_neural(self.gray,self.bottom,self.model_path,orientation=self.orientation,
                                  surface=surface,valid=self.valid,device=self.neural_device,image_hash=self.image_hash)
        else:raise ValueError('Неизвестный метод сегментации.')
        self.surface,self.inner = result.surface,result.inner
        if self.orientation=='AUTO':self.detected_orientation=result.diagnostics['orientation']
        self.warnings = result.warnings
        score_key='neural_probability_margin' if self.segmentation_backend=='neural' else 'texture_contrast_score'
        self.diagnostics = result.diagnostics | {score_key:result.confidence,
                                                "segmentation_rectangles":self.rectangles.copy(),"auto_analyzed":True}
        self.boundaries_reviewed = False
        self.remeasure()

    def remeasure(self) -> None:
        """Рассчитать локальные отрезки с геометрической маской образца."""
        invalid=self.measurement_exclusion_mask()
        self.rows = measure(self.surface,self.inner,self.step,self.method,invalid,self.normal_window,
                            endpoint_mask=self.service_endpoint_mask())
        self.diagnostics['endpoint_measurements'] = sum(r['endpoint'] for r in self.rows)
        if not self.rows:
            raise ValueError("Нет допустимых измерений: проверьте границы, маску и метод.")
        self.check_quality()

    def measurement_exclusion_mask(self) -> NDArray[np.bool_]:
        """Для целых отрезков исключить ROI, ручные дефекты и внешний фон.

        Подписи проверяются только в P/Q: расстояние до S определяется по
        наблюдаемым концам и может пересекать букву внутри слоя.
        """
        validate_layer(self.surface,self.inner,(self.bottom,self.gray.shape[1]),self.resolved_orientation)
        # Геометрическая область образца, без пороговой маски пор/включений.
        frame=self.frame;s=frame.to_canonical(self.surface);s=s[np.argsort(s[:,1])]
        ch,cw=frame.canonical_shape
        sample=np.arange(cw)[None,:] <= np.interp(np.arange(ch),s[:,1],s[:,0])[:,None]+.75
        original_sample=np.rot90(sample,-frame.turns)
        invalid=~analysis_mask(self.gray.shape,self.bottom,self.rectangles)
        invalid[:self.bottom] |= ~original_sample
        return invalid

    def service_endpoint_mask(self) -> NDArray[np.bool_]:
        """Штрихи подписей: запрещены как наблюдаемые точки P/Q, а не длина пути."""
        mask=np.zeros(self.gray.shape,bool)
        if self.exclude_service_marks:
            for x0,y0,x1,y1 in self.service_rectangles:mask[y0:y1+1,x0:x1+1]=True
        return mask

    def values(self, preview: bool = False) -> NDArray[np.float64]:
        """Перевести d_px в мкм по индивидуальному k, иначе вернуть пиксели.

        preview разрешает коэффициент автоматической калибровки после полного
        алгоритмического контроля. По умолчанию прежняя строгая семантика.
        """
        k=self.display_k if preview else self.k
        return np.array([r['distance_px'] for r in self.rows])*(k if k is not None else 1)

    def document(self) -> dict[str,Any]:
        """Снимок состояния для воспроизводимости, без изменения исходных данных."""
        versions = {}
        for package in ("numpy","scipy","opencv-python","PySide6","matplotlib","tifffile","openpyxl"):
            try: versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: versions[package] = None
        return {"schema_version":SCHEMA_VERSION,"created_utc":datetime.now(timezone.utc).isoformat(),
                "image_path":self.image_path,"image_sha256":self.image_hash,
                "image_shape":list(self.gray.shape),"coordinate_convention":"xy; pixel centers; origin top left",
                "calibration":self.calibration.to_dict() if self.calibration else None,
                "parameters":{"bottom":self.bottom,"sensitivity":self.sensitivity,"step":self.step,
                              "method":self.method,"normal_window":self.normal_window,"orientation":self.orientation,
                              "segmentation_backend":self.segmentation_backend,"model_path":self.model_path,
                              "neural_device":self.neural_device,"exclude_service_marks":self.exclude_service_marks},
                "detected_orientation":self.detected_orientation,"footer_limit":self.footer_limit,
                "scale_length_hint":self.scale_length_hint,
                "service_rectangles":self.service_rectangles,"service_mask_version":1,
                "manual_edits":self.manual_edits,"statuses":self.statuses,
                "review_state":self.review_state,
                "quality_report":self.quality_report.to_dict() if self.quality_report else None,
                "validation_config":asdict(self.validation_config),
                "rectangles":self.rectangles,"anchors":self.anchors,
                "surface":self.surface.tolist(),"inner":self.inner.tolist(),
                "boundaries_reviewed":self.boundaries_reviewed,"independent":self.independent,
                "status":self.status,"warnings":self.warnings,"diagnostics":self.diagnostics,
                "python":platform.python_version(),"versions":versions}

    def save(self,path: str|Path) -> None:
        """Записать JSON с относительным путём, хешем исходника и историей правок."""
        if Path(path).resolve()==Path(self.image_path).resolve():
            raise ValueError("Нельзя перезаписывать исходное изображение файлом проекта.")
        doc=self.document()
        try:doc['image_relative_path']=os.path.relpath(self.image_path,Path(path).resolve().parent)
        except ValueError:doc['image_relative_path']=None
        write_json(path,doc)

    @classmethod
    def restore(cls,path: str|Path,image_path: str|Path|None=None) -> Project:
        """Восстановить старую или новую схему и заново проверить геометрию."""
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get('schema_version') not in (1,SCHEMA_VERSION):
            raise ValueError("Неизвестная версия проекта.")
        candidate = Path(image_path or d['image_path'])
        if not candidate.exists():
            candidate = path.parent / (d.get('image_relative_path') or Path(d['image_path']).name)
        p = cls.open(candidate)
        if p.image_hash != d['image_sha256']:
            raise ValueError("SHA-256 изображения отличается: проект относится к другому исходнику.")
        if d.get('calibration'):
            c = d['calibration']; p.calibration = Calibration(c['points'],c['length_um'],c['source'],c['confirmed'],
                                                            c.get('nominal_confirmed',False),c.get('detection_reliable',False))
            _ = p.calibration.length_px
            if p.calibration.confirmed:_=p.calibration.um_per_px
        else:
            p.calibration = None
        for key,value in d['parameters'].items():
            if key not in ('bottom','sensitivity','step','method','normal_window','orientation',
                           'segmentation_backend','model_path','neural_device','exclude_service_marks'):
                raise ValueError("Неизвестный параметр проекта.")
            setattr(p,key,value)
        p.orientation=d['parameters'].get('orientation','RIGHT')
        p.detected_orientation=d.get('detected_orientation','RIGHT')
        p.footer_limit=d.get('footer_limit',p.footer_limit)
        p.service_rectangles=d.get('service_rectangles',p.service_rectangles)
        p.manual_edits=d.get('manual_edits',[])
        p.scale_length_hint=d.get('scale_length_hint',p.calibration.length_um if p.calibration else None)
        p.rectangles = d['rectangles']; p.anchors = d['anchors']
        p.surface = np.asarray(d['surface'],float).reshape(-1,2)
        p.inner = np.asarray(d['inner'],float).reshape(-1,2)
        p.boundaries_reviewed = bool(d['boundaries_reviewed']); p.independent = bool(d.get('independent',False))
        p.warnings = d.get('warnings',[]); p.diagnostics = d.get('diagnostics',{})
        p.validation_config=ValidationConfig(**d.get('validation_config',{}))
        if d.get('quality_report'):p.quality_report=QualityReport.from_dict(d['quality_report'])
        if len(p.surface)>1 and len(p.inner)>1:
            p.remeasure()
        return p


def _clean_json(value: Any) -> Any:
    """Преобразовать динамическое JSON-дерево NumPy; NaN/inf записать как null."""
    if isinstance(value,dict): return {str(k):_clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [_clean_json(v) for v in value]
    if isinstance(value,(np.bool_,)): return bool(value)
    if isinstance(value,(np.integer,)): return int(value)
    if isinstance(value,(float,np.floating)): return float(value) if np.isfinite(value) else None
    return value


def write_json(path: str|Path,data: Any) -> None:
    """Сохранить UTF-8 JSON без нестандартных литералов NaN/Infinity."""
    Path(path).write_text(json.dumps(_clean_json(data),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def export_results(project: Project,directory: str|Path) -> Path:
    """Экспорт помечается статусом; черновик никогда не объявляется экспериментом."""
    if not project.rows:
        raise ValueError("Сначала выполните анализ.")
    out = Path(directory); out.mkdir(parents=True,exist_ok=True)
    names=['project.json','analysis.json','measurements.csv','statistics.xlsx','overlay.png','histogram.png']
    if any((out/name).resolve()==Path(project.image_path).resolve() for name in names):
        raise ValueError("Папка экспорта содержит оригинал с совпадающим именем. Выберите другую папку.")
    # Защита исходного TIFF: все имена экспорта отличаются от его имени.
    project.check_quality()
    k = project.display_k; values = project.values(preview=True)
    summary = summarize(values)
    fits = fit_distributions(values,independent=project.independent)
    unit='мкм' if k is not None else 'px'
    for fit in fits:fit['named_parameters']=distribution_parameters(fit,unit)
    doc = project.document()
    doc.update(summary=summary,unit="um" if k is not None else "px",fits=fits)
    project.save(out/"project.json")
    write_json(out/"analysis.json",doc)
    rows = []
    for r in project.rows:
        rows.append({**r,"distance_um":r['distance_px']*k if k is not None else None,
                     "surface_arc_um":r['surface_arc_px']*k if k is not None else None,
                     "status":project.status,"method":project.method,"orientation":project.resolved_orientation,
                     "scale_confirmed":bool(project.calibration and project.calibration.confirmed),
                     "calibration_automatic":k is not None and project.k is None,
                     "review_state":project.review_state,"boundaries_reviewed":project.boundaries_reviewed,
                     "segmentation_reliable":project.diagnostics.get('segmentation_reliable')})
    with (out/"measurements.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    book = Workbook(); sheet = book.active;sheet.title="Статистика"
    sheet.append(["Показатель","Значение","Единицы"])
    sheet.append(["Статус",project.status,""])
    for name,value in summary.items(): sheet.append([SUMMARY_LABELS[name],value,"шт." if name=='N' else unit])
    sheet.append(["Зависимость","Соседние измерения могут быть зависимы; N не число независимых образцов.",""])
    fit_sheet=book.create_sheet("Распределения")
    fit_sheet.append(["Модель","Параметры","χ²","df","p (если применим)","Предупреждения"])
    for f in fits:
        fit_sheet.append([MODEL_LABELS[f['name']],format_distribution_parameters(f,unit),f.get('chi2'),f.get('df'),f.get('p_value'),"; ".join(f.get('warnings',[]))])
    parameters=book.create_sheet('Параметры моделей')
    parameters.append(['Распределение','Параметр','Значение','Единицы','Физический смысл'])
    for fit in fits:
        for parameter in fit['named_parameters']:
            parameters.append([MODEL_LABELS[fit['name']],parameter['symbol'],parameter['value'],parameter['unit'],parameter['description']])
    data_sheet=book.create_sheet("Измерения"); data_sheet.append(list(rows[0]))
    for r in rows: data_sheet.append(list(r.values()))
    for ws in book:
        ws.freeze_panes="A2";ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]: cell.font=Font(bold=True,color="FFFFFF");cell.fill=PatternFill("solid",fgColor="245675")
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width=min(65,max(14,max(len(str(c.value or '')) for c in col[:40])+2))
    book.save(out/"statistics.xlsx")
    fig=overlay_figure(project.gray,project.surface,project.inner,project.rows,k,project.status,project.rectangles)
    save_figure(fig,out/"overlay.png",dpi=120);fig.clear()
    fig=histogram_figure(values,k,fits,project.status);save_figure(fig,out/"histogram.png");fig.clear()
    return out
