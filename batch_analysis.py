"""Пакетный анализ через существующий Project; независимая калибровка кадров.

Не объединяет локальные отсчёты в псевдонезависимую общую выборку.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Callable, Mapping, Sequence
import copy
from typing import Any
from pathlib import Path
import csv
import hashlib
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
from workflow import Project,export_results,write_json
from statistics import summarize
from visualization import (comparison_figure,save_figure,comparison_thickness_figure,
                           distributions_figure,comparable_items)
from orientation import SIDE_LABELS
from app_settings import DEFAULT_SCALE_BAR_UM
from image_processing import sha256,detect_service_marks,suggest_analysis_extent
from quality_control import ValidationConfig, AUTO_PASSED, NEEDS_REVIEW, USER_CONFIRMED


@dataclass
class BatchItem:
    """Один файл пакета; ошибка и папка экспорта отделены от данных Project."""
    path: str
    project: Project | None = None
    error: str = ''
    output: str = ''


def collect_images(paths: Sequence[str | Path] = (),folder: str | Path | None = None) -> list[str]:
    """Собрать уникальные TIFF верхнего уровня, сохраняя стабильный порядок."""
    candidates=list(paths)
    if folder is not None:
        candidates.extend(sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.tif','.tiff') and p.is_file()))
    unique={}
    for p in candidates:
        path=Path(p).resolve()
        if path.suffix.lower() not in ('.tif','.tiff'):continue
        unique[str(path).casefold()]=str(path)
    return list(unique.values())


def apply_nominal_length(items: Sequence[BatchItem],length_um: float,paths: set[str]|None=None) -> int:
    """Явная массовая смена номинала без общего коэффициента мкм/px.

    Пиксельные концы каждой линейки и расстояния сохраняются. Изменённые
    калибровки теряют подтверждение, одинаковые значения не инвалидируются.
    """
    if not np.isfinite(length_um) or length_um<=0:raise ValueError('Укажите положительную длину линейки в мкм.')
    changed=0
    for item in items:
        if paths is not None and item.path not in paths:continue
        p=item.project
        if p is None:continue
        previous=p.calibration.length_um if p.calibration else p.scale_length_hint
        p.scale_length_hint=length_um
        modified=p.calibration.set_nominal(length_um) if p.calibration else previous!=length_um
        if modified:
            changed+=1
            p.manual_edits.append({'kind':'calibration_nominal','old_length_um':previous,'length_um':length_um,
                                   'scope':'batch_all' if paths is None else 'batch_selected',
                                   'created_utc':datetime.now(timezone.utc).isoformat()})
            if p.rows:p.check_quality()
    return changed


def comparison_record(item: BatchItem) -> dict[str, Any]:
    """Подготовить строку сравнения с раздельными авто- и ручными признаками."""
    p=item.project
    record=dict(file=Path(item.path).name,path=item.path,orientation=None,scale_um_per_px=None,
                scale_candidate_um_per_px=None,scale_confirmed=False,boundaries_reviewed=False,
                method=None,step_px=None,error=item.error,review_state=NEEDS_REVIEW,auto_quality_passed=False,
                nominal_confirmed=False,calibration_automatic=False,
                N=0,mean_um=None,std_um=None,median_um=None,min_um=None,max_um=None,
                status=item.error or 'Не обработан',output=item.output,
                segmentation_backend=None,model_sha256=None,model_training_image=None)
    if p is None:return record
    report=p.check_quality() if p.rows else None
    reliable=(report.passed or p.boundaries_reviewed) and not report.has_errors if report else False
    record.update(orientation=p.detected_orientation if p.orientation=='AUTO' else p.orientation,
                  scale_um_per_px=p.display_k,scale_confirmed=bool(p.calibration and p.calibration.confirmed),
                  boundaries_reviewed=p.boundaries_reviewed,N=len(p.rows),status='; '.join(p.statuses),
                  method=p.method,step_px=p.step,review_state=p.review_state,
                  auto_quality_passed=bool(report and report.passed),
                  nominal_confirmed=bool(p.calibration and (p.calibration.confirmed or p.calibration.nominal_confirmed)),
                  calibration_automatic=p.display_k is not None and p.k is None)
    record.update(segmentation_backend=p.segmentation_backend,model_sha256=p.diagnostics.get('model_sha256'),
                  model_training_image=p.diagnostics.get('model_training_image'))
    if p.calibration and p.calibration.length_um is not None:
        record['scale_candidate_um_per_px']=p.calibration.um_per_px
    if report and report.warnings:record['status']+='; '+'; '.join(report.warnings)
    if item.error:record['status']+='; '+item.error
    if p.rows and p.display_k is not None and reliable and not item.error:
        s=summarize(p.values(preview=True))
        for key in ('mean','std','median','min','max'):record[key+'_um']=s[key]
    return record


def analyze_batch(paths: Sequence[str | Path],output: str | Path,
                  lengths_um: Mapping[str, float | None] | None = None,orientation: str = 'AUTO',
                  callback: Callable[[int,int,BatchItem],None] | None = None, *,
                  confirmed_nominals: set[str] | None = None,
                  existing_projects: Mapping[str,Project] | None = None,
                  validation_config: ValidationConfig | None = None,
                  segmentation_backend: str|None=None,model_path: str|None=None,
                  neural_device: str='auto',full_structure: bool=False) -> list[BatchItem]:
    """Ошибка одного файла не прерывает остальные. Номиналы не подтверждают k.

    lengths_um — отображение полного пути в номинал; никакого общего масштаба.
    """
    items=[];lengths_um=lengths_um or {};out=Path(output);out.mkdir(parents=True,exist_ok=True)
    resolved=collect_images(paths);existing_projects=existing_projects or {}
    for index,path in enumerate(resolved):
        item=BatchItem(path);items.append(item)
        try:
            p=Project.open(path,length_um=lengths_um.get(path,DEFAULT_SCALE_BAR_UM))
            previous=existing_projects.get(path)
            if previous is not None:
                if previous.image_hash!=p.image_hash:
                    raise ValueError('Исходник изменился: прежняя калибровка и подтверждение не перенесены.')
                # Сохранённый k, ручная разметка и отсчёты не заменяются
                # повторным предложением номинала 50 мкм.
                p=copy.deepcopy(previous)
            item.project=p
            change=(segmentation_backend is not None and
                    (p.segmentation_backend!=segmentation_backend or
                     (segmentation_backend=='neural' and (p.model_path!=model_path or
                       (model_path and Path(model_path).is_file() and p.diagnostics.get('model_sha256')!=sha256(model_path))))))
            if full_structure:
                marks=detect_service_marks(p.gray);extent=suggest_analysis_extent(p.gray,marks)
                change=change or p.bottom!=extent or p.service_rectangles!=marks or not p.exclude_service_marks
            if change and previous is not None and p.boundaries_reviewed:
                raise ValueError('Подтверждённый проект сохранён. Для смены алгоритма откройте кадр в редакторе и выполните явный повторный анализ.')
            if full_structure and change:p.configure_full_structure()
            if segmentation_backend is not None:
                p.segmentation_backend=segmentation_backend
                if segmentation_backend=='neural':p.model_path=model_path;p.neural_device=neural_device
            if validation_config is not None:p.validation_config=validation_config
            if p.calibration and path in (confirmed_nominals or set()) and not p.calibration.confirmed:
                p.calibration.nominal_confirmed=p.calibration.length_um is not None
            if previous is not None and p.rows and not change:
                p.check_quality()
            else:
                p.orientation=orientation
                p.analyze()
                if change:p.diagnostics['reanalysis_reason']='Явно изменены алгоритм, модель или область анализа в пакетном окне.'
        except Exception as exc:
            item.error=f'{type(exc).__name__}: {exc}'
            if item.project is not None:item.project.warnings.append(item.error)
        if callback:callback(index,len(resolved),item)
    export_batch(items,out)
    return items


def export_batch(items: Sequence[BatchItem],output: str | Path) -> list[dict[str,Any]]:
    """Записать индивидуальные проекты и самостоятельные рисунки в 300 DPI."""
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    # Проверка всех путей до записи: в том числе защита оригинала, выбранного
    # в качестве файла с именем сравнения.
    sources={Path(item.path).resolve() for item in items}
    names=('comparison.csv','comparison.xlsx','batch.json','comparison.png','comparison_thickness.png','distributions.png')
    if any((out/name).resolve() in sources for name in names):raise ValueError('Экспорт пересекается с исходником.')
    for item in items:
        p=item.project
        if p is None:continue
        suffix=hashlib.sha256(item.path.encode('utf-8')).hexdigest()[:8]
        sub=out/(Path(item.path).stem+'_'+suffix)
        sub.mkdir(parents=True,exist_ok=True);item.output=str(sub.resolve())
        if p.rows:export_results(p,sub)
        else:
            p.save(sub/'project.json')
            write_json(sub/'error.json',{'error':item.error,'statuses':p.statuses})
    records=[comparison_record(item) for item in items]
    write_json(out/'batch.json',{'schema_version':1,'images':records,
                'note':'Локальные точки разных снимков не объединены. Количество полей зрения не является количеством независимых образцов. Для сравнения нужны ручная калибровка или подтверждённый номинал и успешная автопроверка. Автоматические границы помечены как предварительные; ручное подтверждение хранится отдельно.',
                'projects':[str(Path(item.output)/'project.json') if item.output else None for item in items]})
    headers=list(records[0]) if records else list(comparison_record(BatchItem('')).keys())
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=headers);writer.writeheader();writer.writerows(records)
    book=Workbook();ws=book.active;ws.title='Сравнение снимков';ws.append(headers)
    for record in records:ws.append(list(record.values()))
    ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='245675')
    for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(14,max(len(str(c.value or '')) for c in col[:40])+2))
    notes=book.create_sheet('Методика сравнения')
    notes.append(['Поля зрения анализируются отдельно. Расстояния переводятся по индивидуальному k.'])
    notes.append(['Нет объединённой выборки локальных точек; средние, SD и диапазоны относятся к каждому снимку.'])
    notes.append(['Автопроверка разрешает предварительные значения при подтверждённом номинале и надёжно найденной линейке.'])
    notes.append(['Автопроверка не означает ручного подтверждения; ручные флаги и предупреждения сохранены отдельно.'])
    notes.column_dimensions['A'].width=120
    book.save(out/'comparison.xlsx')
    fig=comparison_figure(items);save_figure(fig,out/'comparison.png');fig.clear()
    fig=comparison_thickness_figure(items);save_figure(fig,out/'comparison_thickness.png',dpi=300);fig.clear()
    fig=distributions_figure(items);save_figure(fig,out/'distributions.png',dpi=300);fig.clear()
    return records


def restore_batch(path: str | Path) -> list[BatchItem]:
    """Восстановить собственные калибровки и подтверждения, не применяя default."""
    import json
    path=Path(path);d=json.loads(path.read_text(encoding='utf-8'));items=[]
    for record,projectpath in zip(d['images'],d['projects']):
        item=BatchItem(record['path'],error=record.get('error',''))
        if projectpath:
            pp=Path(projectpath)
            if not pp.exists():pp=path.parent/Path(record['output']).name/'project.json'
            try:
                item.project=Project.restore(pp);item.output=str(pp.parent);item.path=item.project.image_path
            except Exception as exc:item.error=str(exc)
        else:item.error=record['status']
        items.append(item)
    return items


def confirm_selected_results(items: Sequence[BatchItem], paths: set[str], *, user_action: bool = False) -> tuple[int,list[str]]:
    """Подтвердить выбранные строки исключительно явным действием оператора.

    Человек может принять предупреждение о текстуре после осмотра, но не
    может этой кнопкой создать отсутствующую линейку или убрать пересечение.
    """
    if not user_action:
        raise ValueError('Ручное подтверждение разрешено только явным действием пользователя.')
    count=0;messages=[]
    for item in items:
        if item.path not in paths:continue
        p=item.project
        try:
            if p is None or not p.rows or item.error:raise ValueError(item.error or 'Нет допустимых измерений.')
            report=p.check_quality()
            if report.has_errors:raise ValueError('; '.join(report.warnings))
            if p.calibration is None:raise ValueError('Масштабная линейка не найдена: нужны ручные точки.')
            _=p.calibration.um_per_px
            points=np.asarray(p.calibration.points);h,w=p.gray.shape
            if not np.all((points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)):
                raise ValueError('Концы линейки находятся вне изображения.')
            p.calibration.confirmed=True;p.calibration.nominal_confirmed=True;p.boundaries_reviewed=True
            p.manual_edits.append({'kind':'user_confirmation','scope':'batch_selection',
                                   'created_utc':datetime.now(timezone.utc).isoformat()})
            p.check_quality();count+=1
        except (ValueError,TypeError) as exc:
            messages.append(Path(item.path).name+': '+str(exc))
    return count,messages
