"""Адаптивный Qt-холст одного научного графика и его независимое окно.

Один FigureCanvasQTAgg занимает всю полезную область вкладки. Вынесенное
окно получает независимую копию показанного Figure: один Figure нельзя
одновременно прикреплять к двум Qt-холстам. Экспорт использует снимок данных
в исходном размере фабрики, поэтому смена выбора не подменяет рисунок.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import copy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QFileDialog,QHBoxLayout,QMessageBox,QPushButton,
                               QSizePolicy,QVBoxLayout,QWidget)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT

from app_settings import ApplicationSettings
from visualization import save_figure


class PlotPanel(QWidget):
    """Один растягиваемый график с экспортом 300 DPI и отдельным окном."""

    def __init__(self, settings: ApplicationSettings, parent: QWidget | None = None, *, detached: bool = False) -> None:
        """Создать адаптивный холст, панель навигации и явный экспорт PNG."""
        super().__init__(parent)
        self.settings=settings
        self.builder: Callable[[],Figure] | None=None
        self.template: Figure|None=None
        self.windows: list[QDialog]=[]
        self.protected_paths: set[Path]=set()
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.canvas=FigureCanvasQTAgg(Figure(figsize=(11,6),constrained_layout=True))
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.canvas.setMinimumHeight(400)
        self.toolbar=NavigationToolbar2QT(self.canvas,self)
        controls=QHBoxLayout();controls.addWidget(self.toolbar,1)
        self.export_button=QPushButton('PNG · 300 DPI');self.export_button.clicked.connect(self.export_png)
        controls.addWidget(self.export_button)
        self.detach_button=QPushButton('Открыть график в отдельном окне')
        self.detach_button.clicked.connect(self.open_separate);self.detach_button.setVisible(not detached)
        controls.addWidget(self.detach_button)
        layout.addLayout(controls);layout.addWidget(self.canvas,1)
        self.setMinimumHeight(445)

    def set_builder(self, builder: Callable[[],Figure]) -> None:
        """Обновить данные; изменение размеров затем обслуживает сам Qt-холст."""
        self.builder=builder
        old=self.canvas.figure
        figure=builder()
        # Экспорт и отдельное окно фиксируют именно показанные данные.
        # Фабрика может читать текущие контролы основного окна, поэтому её
        # повторный вызов после смены выбора дал бы другой рисунок.
        if self.template is not None:self.template.clear()
        self.template=copy.deepcopy(figure)
        figure.set_canvas(self.canvas);self.canvas.figure=figure
        # При смене Figure уже существующий QWidget не получает resizeEvent.
        # Без синхронизации renderer сохраняет figsize фабрики и обрезает оси
        # по границам Qt-холста даже при включённом constrained_layout.
        figure.set_size_inches(max(1,self.canvas.width())/figure.dpi,
                               max(1,self.canvas.height())/figure.dpi,forward=False)
        self.toolbar.update()
        old.clear()
        self.canvas.draw_idle()

    def export_to(self, path: str | Path) -> Path:
        """Экспортировать текущий рисунок с сохранением 300 DPI в метаданных PNG."""
        path=Path(path).with_suffix('.png')
        if path.resolve() in self.protected_paths:
            raise ValueError('Графиком нельзя перезаписывать исходное изображение.')
        # Экспортный холст независим от текущего размера маленького окна.
        figure=copy.deepcopy(self.template) if self.template is not None else self.canvas.figure
        save_figure(figure,path,dpi=300)
        if figure is not self.canvas.figure:figure.clear()
        self.settings.set_value('files/last_folder',str(path.resolve().parent))
        return path

    def export_png(self) -> None:
        """Запросить путь научного PNG и показать причину возможной ошибки."""
        path,_=QFileDialog.getSaveFileName(self,'Экспорт графика — 300 DPI',
                                         str(Path(self.settings.last_folder)/'graph.png'),'PNG (*.png)')
        if path:
            try:self.export_to(path)
            except (ValueError,OSError) as exc:QMessageBox.warning(self,'Экспорт графика',str(exc))

    def open_separate(self) -> QDialog | None:
        """Показать самостоятельное окно, не отнимая Figure у исходной вкладки."""
        if self.template is None:return None
        window=QDialog(self.window());window.setWindowTitle('WC — научный график')
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.resize(1150,750)
        layout=QVBoxLayout(window);panel=PlotPanel(self.settings,window,detached=True)
        snapshot=copy.deepcopy(self.template)
        panel.protected_paths=self.protected_paths.copy()
        panel.set_builder(lambda:copy.deepcopy(snapshot))
        layout.addWidget(panel);self.windows.append(window)
        window.finished.connect(lambda _:self.windows.remove(window) if window in self.windows else None)
        window.show()
        return window
