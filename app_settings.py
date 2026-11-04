"""QSettings: интерфейс и пороги проверки отдельно от экспериментальных данных.

Настройки не хранят общий коэффициент мкм/px. Сохраняется только предлагаемый
номинал новой линейки; индивидуальная калибровка остаётся в каждом Project.
"""
from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
import os
from typing import Any

from PySide6.QtCore import QSettings
import numpy as np

from quality_control import ValidationConfig

DEFAULT_SCALE_BAR_UM: float = 50.0


class ApplicationSettings:
    """Доступ к INI QSettings с возможностью изолировать тесты отдельным файлом."""

    def __init__(self, path: str | Path | None = None) -> None:
        """Выбрать INI проекта либо явно заданный изолированный файл настроек."""
        target = path or os.environ.get('WC_ANALYSIS_SETTINGS') or Path(__file__).with_name('.wc_analysis.ini')
        self.store = QSettings(str(target), QSettings.Format.IniFormat)

    def value(self, key: str, default: Any = None) -> Any:
        """Получить динамическое значение Qt (число, строку, список, QByteArray)."""
        return self.store.value(key, default)

    def set_value(self, key: str, value: Any) -> None:
        """Записать настройку, не изменяя параметры сохранённых проектов."""
        self.store.setValue(key, value)

    def number(self, key: str, default: float, minimum: float, maximum: float) -> float:
        """Прочитать число, защищаясь от устаревшего или повреждённого INI."""
        try:
            value = float(self.value(key, default))
            return float(np.clip(value, minimum, maximum)) if np.isfinite(value) else default
        except (ValueError, TypeError):
            return default

    def boolean(self, key: str, default: bool) -> bool:
        """Разобрать bool независимо от строкового представления Qt INI."""
        value = self.value(key, default)
        return str(value).lower() in ('1', 'true', 'yes') if isinstance(value, str) else bool(value)

    @property
    def default_scale_um(self) -> float:
        """Номинальная физическая длина новой линейки, а не размер пикселя."""
        return self.number('calibration/default_um', DEFAULT_SCALE_BAR_UM, .001, 1e6)

    @property
    def last_folder(self) -> str:
        """Последняя папка файловых диалогов; при её исчезновении — проект."""
        path = Path(str(self.value('files/last_folder', Path(__file__).parent)))
        return str(path if path.is_dir() else Path(__file__).parent)

    @property
    def validation(self) -> ValidationConfig:
        """Восстановить параметры контроля с проверкой допустимых диапазонов."""
        defaults = ValidationConfig()
        values: dict[str, Any] = {}
        for descriptor in fields(defaults):
            key = descriptor.name
            default = getattr(defaults, key)
            if isinstance(default, bool):
                values[key] = self.boolean('validation/'+key, default)
            elif isinstance(default, int):
                values[key] = int(self.number('validation/'+key, default, 2 if key=='minimum_measurements' else 8, 10000))
            else:
                maximum = 1 if key.endswith('fraction_limit') else 1e6
                values[key] = self.number('validation/'+key, default, 0 if key.endswith('fraction_limit') else 1e-12, maximum)
        return ValidationConfig(**values)

    def save_validation(self, config: ValidationConfig) -> None:
        """Сохранить настройки алгоритмических проверок между запусками."""
        for key, value in asdict(config).items():
            self.set_value('validation/'+key, value)

    def sync(self) -> None:
        """Сбросить отложенные записи QSettings в INI."""
        self.store.sync()
