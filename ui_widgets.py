"""Общие виджеты и оформление WC: колёсико прокручивает страницу, а не параметры."""
from __future__ import annotations

from PySide6.QtCore import Qt,QSize
from PySide6.QtGui import QColor,QWheelEvent
from PySide6.QtWidgets import (QComboBox,QDoubleSpinBox,QSpinBox,QTabBar,QTabWidget,
                              QWidget,QListView,QStyledItemDelegate)


class SafeComboBox(QComboBox):
    """Список изменяется щелчком или клавиатурой, но не случайным колесом."""
    def __init__(self,parent: QWidget|None=None) -> None:
        """Рисовать пункты Qt с явными цветами, включая тёмную тему Windows."""
        super().__init__(parent)
        # Нативный делегат Windows может брать белый текст из системной темы
        # для нашего белого popup. QListView и обычный делегат используют QSS.
        view=QListView(self)
        view.setItemDelegate(QStyledItemDelegate(view))
        view.setStyleSheet('QListView { background:white; color:#24344b; '
                          'selection-background-color:#d7e8ff; selection-color:#183858; '
                          'border:1px solid #ccd8e7; outline:0; } '
                          'QListView::item { min-height:24px; padding:4px 8px; } '
                          'QListView::item:selected { background:#d7e8ff; color:#183858; } '
                          'QListView::item:disabled { color:#8795a8; }')
        self.setView(view)

    def wheelEvent(self,event: QWheelEvent) -> None:
        """Передать прокрутку родителю, не меняя выбранный пункт."""
        event.ignore()


class SafeDoubleSpinBox(QDoubleSpinBox):
    """Числовой параметр с защищённым от прокрутки значением."""
    def __init__(self,parent: QWidget|None=None) -> None:
        """Применять набранное число после Enter/ухода из поля."""
        super().__init__(parent);self.setKeyboardTracking(False)
    def wheelEvent(self,event: QWheelEvent) -> None:
        """Колёсико не меняет физический номинал или чувствительность."""
        event.ignore()


class SafeSpinBox(QSpinBox):
    """Целочисленный параметр меняется только явным вводом/стрелками."""
    def __init__(self,parent: QWidget|None=None) -> None:
        """Не пересчитывать результаты после каждой промежуточной цифры."""
        super().__init__(parent);self.setKeyboardTracking(False)
    def wheelEvent(self,event: QWheelEvent) -> None:
        """Не превращать прокрутку окна в изменение числа интервалов."""
        event.ignore()


class SafeTabBar(QTabBar):
    """Вкладки не переключаются при прокрутке страницы или графика."""
    def tabInserted(self,index: int) -> None:
        """Задать читаемый цвет независимо от системной темы Windows."""
        super().tabInserted(index)
        self.setTabTextColor(index,QColor('#24344b'))
        self.setTabToolTip(index,self.tabText(index))

    def tabSizeHint(self,index: int) -> QSize:
        """Сохранить место для кириллицы при увеличенном масштабе экрана."""
        size=super().tabSizeHint(index);metrics=self.fontMetrics()
        return QSize(max(size.width(),metrics.horizontalAdvance(self.tabText(index))+32),
                     max(size.height(),metrics.height()+22))

    def wheelEvent(self,event: QWheelEvent) -> None:
        """Сохранить текущую вкладку; мышь и клавиатура работают как обычно."""
        event.ignore()


class SafeTabWidget(QTabWidget):
    """QTabWidget с обычной навигацией и безопасной полосой вкладок."""
    def __init__(self,parent: QWidget|None=None) -> None:
        """Установить защищённый QTabBar во всех окнах приложения."""
        super().__init__(parent);self.setTabBar(SafeTabBar(self))
        self.tabBar().setElideMode(Qt.TextElideMode.ElideNone)
        self.tabBar().setUsesScrollButtons(True)
        self.tabBar().setExpanding(False)
        self.setTabBarAutoHide(False)


APP_STYLE="""
QMainWindow,QDialog { background:#f3f6fb; color:#24344b; }
QLabel { color:#24344b; }
QGroupBox { background:white; border:1px solid #dce4f0; border-radius:10px;
  margin-top:15px; padding:18px 10px 10px; font-weight:600; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 5px; color:#335675; }
QPushButton { background:white; border:1px solid #ccd8e7; border-radius:7px; padding:7px 11px; color:#24344b; }
QPushButton:hover { background:#eaf2ff; border-color:#8aafd9; }
QPushButton:pressed { background:#dceaff; }
QPushButton:disabled { color:#96a3b3; background:#eef2f7; }
QPushButton#primaryAction { background:#2563b9; color:white; border-color:#2563b9; font-weight:600; }
QPushButton#primaryAction:hover { background:#1b519c; }
QPushButton#exportAction { background:#edf9f5; color:#14634f; border-color:#a6d8c8; font-weight:600; }
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox { background:white; color:#24344b; border:1px solid #ced9e7;
  border-radius:5px; padding:4px; min-height:21px; selection-background-color:#caddfa; selection-color:#183858; }
QComboBox:disabled,QLineEdit:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled { color:#8795a8; }
QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus { border-color:#4788d2; }
QTextEdit,QTableWidget { background:white; color:#24344b; border:1px solid #dce4f0;
  border-radius:7px; selection-background-color:#d7e8ff; selection-color:#183858; }
QTableWidget { gridline-color:#e8eef6; alternate-background-color:#f7faff; }
QHeaderView::section { background:#eaf0f8; color:#335675; border:0; border-bottom:1px solid #d6e1ed; padding:7px; font-weight:600; }
QTabWidget::pane { border:1px solid #dbe4ef; background:white; border-radius:7px; }
QTabBar { color:#24344b; font-size:10pt; font-weight:600; }
QTabBar::tab { min-height:22px; padding:9px 15px; margin-right:3px; background:#e8eef7; border:0; color:#24344b; }
QTabBar::tab:selected { background:white; color:#1c5dad; border-bottom:3px solid #3478cc; }
QScrollArea { border:0; background:transparent; }
QSplitter::handle { background:#e1e8f2; }
QSplitter::handle:hover { background:#acc5e4; }
QLabel#statusBanner { background:#fff6de; color:#75561d; border:1px solid #f0dfb2; border-radius:7px; padding:7px 10px; }
QCheckBox { spacing:7px; }
QToolTip { background:#203c58; color:white; border:0; padding:7px; }
"""


def apply_theme(widget: QWidget) -> None:
    """Применить единое спокойное оформление, не меняя научные данные."""
    widget.setStyleSheet(APP_STYLE)
