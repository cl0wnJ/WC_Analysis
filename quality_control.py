"""Алгоритмический контроль качества; он не заменяет металлографическую проверку.

Проверки относятся к конкретным контурам, отсчётам и калибровке. Отпечаток
входов не позволяет выдать старый положительный отчёт после ручной правки.
Поворот проверяет инвариантность геометрии, а не достоверность сегментации WC.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np

from measurements import measure,polyline_arc,project_points,endpoint_is_excluded
from orientation import Frame, detect_orientation, validate_layer

if TYPE_CHECKING:
    from workflow import Project

AUTO_PASSED = 'Автопроверка пройдена'
NEEDS_REVIEW = 'Требуется проверка'
USER_CONFIRMED = 'Подтверждено пользователем'


@dataclass(frozen=True)
class ValidationConfig:
    """Пороговые значения контроля в пикселях и безразмерных отношениях."""

    minimum_measurements: int = 8
    maximum_contour_slope: float = 10.0
    relative_jump_limit: float = .5
    jump_fraction_limit: float = .15
    endpoint_fraction_limit: float = .3
    rotation_tolerance_px: float = 1e-6
    rotation_sample_limit: int = 80
    check_rotation: bool = True

    def __post_init__(self) -> None:
        """Отклонить настройки, которые сделали бы проверку бессмысленной."""
        if self.minimum_measurements < 2 or self.rotation_sample_limit < 8:
            raise ValueError('Для проверки требуется минимум 2 измерения и 8 точек поворотного теста.')
        for value in (self.maximum_contour_slope, self.relative_jump_limit, self.rotation_tolerance_px):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('Пороги автопроверки должны быть конечными положительными числами.')
        if not 0 <= self.jump_fraction_limit <= 1 or not 0 <= self.endpoint_fraction_limit <= 1:
            raise ValueError('Допустимые доли должны находиться между 0 и 1.')


@dataclass
class QualityCheck:
    """Один проверяемый критерий и его диагностическое пояснение."""

    key: str
    label: str
    passed: bool
    detail: str
    severity: str = 'warning'


@dataclass
class QualityReport:
    """Сохраняемый отчёт; ручное подтверждение не входит в его полномочия."""

    fingerprint: str
    config: dict[str, Any]
    checks: list[QualityCheck] = field(default_factory=list)
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def passed(self) -> bool:
        """Успех означает, что выполнены все включённые критерии."""
        return bool(self.checks) and all(check.passed for check in self.checks)

    @property
    def state(self) -> str:
        """Вернуть только алгоритмический статус, никогда статус пользователя."""
        return AUTO_PASSED if self.passed else NEEDS_REVIEW

    @property
    def warnings(self) -> list[str]:
        """Собрать причины неопределённости, пригодные для панели подробностей."""
        return [f'{check.label}: {check.detail}' for check in self.checks if not check.passed]

    @property
    def has_errors(self) -> bool:
        """Геометрические ошибки нельзя принять даже массовым подтверждением."""
        return any(not c.passed and c.severity == 'error' for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать проверку вместе с параметрами и отдельными критериями."""
        return {**asdict(self), 'state': self.state, 'passed': self.passed}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QualityReport:
        """Восстановить отчёт без признания его актуальным до сверки отпечатка."""
        return cls(data['fingerprint'], data['config'],
                   [QualityCheck(**row) for row in data['checks']], data['created_utc'])


def project_fingerprint(project: Project, *, geometry_only: bool = False) -> str:
    """Хешировать численные входы проверки, не включая отображаемые статусы."""
    digest = hashlib.sha256()
    for contour in (project.surface, project.inner):
        digest.update(np.asarray(contour, dtype=np.float64).tobytes())
    data: dict[str, Any] = {
        'shape': project.gray.shape, 'image_hash': project.image_hash,
        'bottom': project.bottom, 'rectangles': project.rectangles,
        'orientation': project.orientation, 'detected': project.detected_orientation,
        'method': project.method, 'step': project.step, 'normal_window': project.normal_window,
        'service_rectangles':project.service_rectangles,'exclude_service_marks':project.exclude_service_marks,
    }
    if not geometry_only:
        data.update(rows=project.rows, calibration=asdict(project.calibration) if project.calibration else None,
                    reliable=project.diagnostics.get('segmentation_reliable'), footer_limit=project.footer_limit,
                    representation=project.diagnostics.get('boundary_representation'),
                    backend=project.segmentation_backend,model_path=project.model_path,
                    photometric_gain=project.diagnostics.get('photometric_gain'),
                    photometry_retry=project.diagnostics.get('legacy_photometry_retry'),
                    model_warning=project.diagnostics.get('model_warning'),
                    model_sha256=project.diagnostics.get('model_sha256'))
    digest.update(json.dumps(data, sort_keys=True, default=str).encode('utf-8'))
    return digest.hexdigest()


def _rotation_error(project: Project, config: ValidationConfig) -> float:
    """Повернуть ROI, маску и контуры; сравнить локальные длины при 90/180/270°.

    Используется один и тот же физический участок, а не новая обрезка снизу
    каждого повёрнутого кадра. Калибровка изотропна и остаётся той же.
    """
    shape = (project.bottom, project.gray.shape[1])
    mask = project.measurement_exclusion_mask()[:project.bottom]
    endmask=project.service_endpoint_mask()[:project.bottom]
    support = project.inner if project.method == 'euclidean' else project.surface
    step = max(project.step, polyline_arc(support)[-1] / config.rotation_sample_limit)
    reference = measure(project.surface, project.inner, step, project.method, mask, project.normal_window,endpoint_mask=endmask)
    if not reference:
        raise ValueError('Нет допустимых отрезков для поворотной проверки.')
    maximum = 0.0
    for side in ('BOTTOM', 'LEFT', 'TOP'):  # Frame задаёт 90°, 180°, 270° CCW.
        frame = Frame(shape, side)
        rotated = measure(frame.to_canonical(project.surface), frame.to_canonical(project.inner),
                          step, project.method, frame.image(mask), project.normal_window,endpoint_mask=frame.image(endmask))
        if len(rotated) != len(reference):
            raise ValueError('Поворот изменил количество допустимых локальных отрезков.')
        for before, after in zip(reference, rotated):
            maximum = max(maximum, abs(before['distance_px'] - after['distance_px']))
    return maximum


def evaluate_quality(project: Project, config: ValidationConfig | None = None) -> QualityReport:
    """Проверить геометрию, калибровку, служебную область и устойчивость отсчётов.

    Общие напоминания о предварительности не являются отказом проверки.
    Неопределённая калибровка или ненадёжная G всегда остаются предупреждением.
    """
    config = config or ValidationConfig()
    report = QualityReport(project_fingerprint(project), asdict(config))

    def add(key: str, label: str, passed: bool, detail: str, severity: str = 'warning') -> None:
        """Привести NumPy-булевы значения к обычному bool для JSON."""
        report.checks.append(QualityCheck(key, label, bool(passed), detail, severity))

    try:
        found = detect_orientation(project.gray, project.bottom, project.valid)
        add('orientation', 'Сторона фона', found.side == project.resolved_orientation,
            f'По содержимому: {found.side or "неоднозначно"}; используется: {project.resolved_orientation}.')
    except (ValueError, IndexError) as exc:
        add('orientation', 'Сторона фона', False, str(exc))

    geometry_ok = False
    try:
        validate_layer(project.surface, project.inner,
                       (project.bottom, project.gray.shape[1]), project.resolved_orientation)
        # Проверка отрезков S и G на пересечения выполняется тем же модулем,
        # который рассчитывает расстояния; это не сравнение только вершин.
        from measurements import _check_nonintersecting
        _check_nonintersecting(np.asarray(project.surface,float), np.asarray(project.inner,float))
        geometry_ok = True
        add('geometry', 'Границы и область образца', True, 'Пересечений нет; G расположена внутри S.', 'error')
    except (ValueError, IndexError, TypeError) as exc:
        add('geometry', 'Границы и область образца', False, str(exc), 'error')

    if geometry_ok:
        plausible = True
        for index,contour in enumerate((project.surface, project.inner)):
            c = project.frame.to_canonical(contour)
            if index==1 and project.diagnostics.get('boundary_representation')=='polyline':
                # Нависание отдельного зерна допускает обратный ход продольной
                # координаты. Проверяем простоту кривой вместо принудительного x(y).
                from measurements import check_simple_polyline
                try:check_simple_polyline(c)
                except ValueError:plausible=False
                continue
            dv = np.diff(c[:, 1]); du = np.diff(c[:, 0])
            monotone = bool(np.all(dv > 0) or np.all(dv < 0))
            slope = np.abs(du) / np.maximum(np.abs(dv), 1e-12)
            plausible &= monotone and bool(np.max(slope, initial=0) <= config.maximum_contour_slope)
        add('continuity', 'Непрерывность контуров', plausible,
            'Проверены поверхность-график и непрерывность G; для свободной кривой проверяется отсутствие самопересечений.')

    rows = project.rows
    measurement_ok = bool(rows)
    if rows:
        p = np.array([[r['p_x'], r['p_y']] for r in rows], float)
        q = np.array([[r['q_x'], r['q_y']] for r in rows], float)
        d = np.array([r['distance_px'] for r in rows], float)
        measurement_ok &= bool(np.isfinite(d).all() and np.all(d > 0))
        measurement_ok &= bool(np.allclose(d, np.linalg.norm(p-q, axis=1), atol=1e-7, rtol=1e-9))
        endpoints_mask=project.service_endpoint_mask()
        measurement_ok &= not any(endpoint_is_excluded(point,endpoints_mask) for point in np.vstack((p,q)))
        if geometry_ok:
            _, error_p, _, _ = project_points(p, project.inner)
            _, error_q, _, _ = project_points(q, project.surface)
            measurement_ok &= bool(max(error_p.max(), error_q.max()) < 1e-6)
            if project.method == 'euclidean':
                # При равных минимумах Q может быть неоднозначна; проверяем
                # минимальную длину, не навязывая конкретную равноправную Q.
                _, minimum, _, _ = project_points(p, project.surface)
                measurement_ok &= bool(np.allclose(d,minimum,atol=1e-7,rtol=1e-9))
    add('measurements', 'Локальные расстояния и точки P/Q', measurement_ok,
        f'Измерений: {len(rows)}; проверяются положительность, единицы px и принадлежность отрезкам контуров.', 'error')
    add('count', 'Объём пространственной выборки', len(rows) >= config.minimum_measurements,
        f'N={len(rows)}; необходимый минимум {config.minimum_measurements}. N не число независимых образцов.')
    if rows:
        order_key = 'inner_arc_px' if project.method == 'euclidean' else 'surface_arc_px'
        ordered = sorted(rows, key=lambda row: row[order_key])
        values = np.array([r['distance_px'] for r in ordered], float)
        fraction = float(np.mean(np.abs(np.diff(values)) > config.relative_jump_limit * np.median(values))) if len(values)>1 else 0.
        add('jumps', 'Скачки толщины', fraction <= config.jump_fraction_limit,
            f'Доля больших скачков: {fraction:.1%}; предел {config.jump_fraction_limit:.1%}.')
        ends = sum(bool(row['endpoint']) for row in rows)/len(rows)
        add('endpoints', 'Краевые эффекты', ends <= config.endpoint_fraction_limit,
            f'Доля минимумов на концах S: {ends:.1%}.')

    reliable = project.diagnostics.get('segmentation_reliable', True)
    add('segmentation', 'Граница крупнозернистого слоя', reliable is not False,
        'G не имеет явных признаков срыва поиска.' if reliable is not False else
        project.diagnostics.get('model_warning','Граница ненадёжна; необходима визуальная проверка/коррекция.'))
    try:
        cal = project.calibration
        if cal is None:
            raise ValueError('Линейка не найдена: коэффициент мкм/px не назначен.')
        k = cal.usable_um_per_px
        if k is None:
            raise ValueError('Физический номинал не подтверждён либо автоматическое обнаружение линейки ненадёжно.')
        h, w = project.gray.shape
        points = np.asarray(cal.points)
        if not np.all((points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)):
            raise ValueError('Концы линейки находятся вне изображения.')
        add('calibration', 'Единицы и индивидуальная калибровка', np.isfinite(k) and k > 0,
            f'k={k:.8g} мкм/px = {cal.length_um:g} мкм / {cal.length_px:.4g} px; ручное подтверждение: {cal.confirmed}.')
    except (ValueError, TypeError, IndexError) as exc:
        add('calibration', 'Единицы и индивидуальная калибровка', False, str(exc))

    try:
        _ = project.valid
        footer_ok = project.footer_limit is None or project.bottom <= project.footer_limit
        if project.calibration and project.calibration.source == 'auto':
            points=np.rint(project.calibration.points).astype(int)
            h,w=project.gray.shape
            inside=(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
            footer_ok &= bool(inside.all() and not np.any(project.valid[points[:,1],points[:,0]]))
        add('roi', 'Служебная область', footer_ok,
            f'Анализ до y={project.bottom}; маскируются только штрихи подписей и линейка, соседняя структура сохраняется.', 'error')
    except ValueError as exc:
        add('roi', 'Служебная область', False, str(exc), 'error')

    if config.check_rotation and geometry_ok and measurement_ok:
        try:
            key = project_fingerprint(project, geometry_only=True) + repr(config.rotation_sample_limit)
            if key not in project._rotation_cache:
                project._rotation_cache[key] = _rotation_error(project, config)
            error = project._rotation_cache[key]
            add('rotation', 'Поворотная согласованность', error <= config.rotation_tolerance_px,
                f'Максимальное изменение d при 90/180/270°: {error:.4g} px.')
        except (ValueError, IndexError) as exc:
            add('rotation', 'Поворотная согласованность', False, str(exc))
    else:
        add('rotation', 'Поворотная согласованность', False,
            'Проверка отключена настройкой или невозможна до исправления геометрии.')
    return report
