"""Интерфейс оператора: все координаты относятся к исходным пикселям."""
from __future__ import annotations
from collections.abc import Callable,Sequence
import copy
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,Signal,QThread,QPointF,QRectF,QByteArray,QSize
from PySide6.QtGui import (QImage,QPixmap,QPen,QColor,QPainterPath,QPolygonF,QPainter,QFontDatabase,QFont,
                          QMouseEvent,QWheelEvent,QCloseEvent)
from PySide6.QtWidgets import (QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,
    QPushButton,QFileDialog,QMessageBox,QLabel,QDoubleSpinBox,QSpinBox,QComboBox,
    QCheckBox,QTextEdit,QTabWidget,QGraphicsView,QGraphicsScene,QGraphicsEllipseItem,QLineEdit,
    QGraphicsItem,QSplitter,QScrollArea,QGroupBox,QTableWidget,QTableWidgetItem,QHeaderView,QApplication,
    QGraphicsSceneMouseEvent,QLayout)
from matplotlib.figure import Figure
from numpy.typing import NDArray
from matplotlib import get_data_path
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from image_processing import as_uint8,Calibration
from workflow import Project,export_results
from statistics import summarize,fit_distributions,distribution_parameters,MODEL_LABELS,SUMMARY_LABELS
from visualization import histogram_figure
from orientation import SIDE_LABELS,edit_contour,detect_orientation
from app_settings import ApplicationSettings
from ui_widgets import (SafeComboBox as QComboBox,SafeSpinBox as QSpinBox,
                        SafeDoubleSpinBox as QDoubleSpinBox,SafeTabWidget as QTabWidget,apply_theme)


class AnalysisWorker(QThread):
    """Расчёт одного проекта в рабочем потоке без обращения к виджетам."""
    succeeded=Signal(object)
    failed=Signal(str)

    def __init__(self,project: Project,use_surface: bool,parent: QWidget|None=None) -> None:
        """Скопировать проект: рабочий поток не изменяет отображаемое состояние."""
        super().__init__(parent);self.project=copy.deepcopy(project);self.use_surface=use_surface

    def run(self) -> None:
        """Выполнить сегментацию и геометрию, передав результат сигналом Qt."""
        try:
            self.project.analyze(self.use_surface)
            self.succeeded.emit(self.project)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ControlPoint(QGraphicsEllipseItem):
    """Перетаскиваемая опорная точка в системе координат исходного SEM."""
    def __init__(self,point: Sequence[float],index: int,callback: Callable[[int,list[float]],None]) -> None:
        """Создать маркер постоянного экранного размера при любом увеличении."""
        super().__init__(-4,-4,8,8)
        self.index=index;self.callback=callback;self.setPos(*point)
        self.setBrush(QColor('orange'));self.setPen(QPen(QColor('black'),1))
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable|QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setZValue(30)

    def mouseReleaseEvent(self,event: QGraphicsSceneMouseEvent) -> None:
        """Передать новую исходную координату после завершения перемещения."""
        super().mouseReleaseEvent(event)
        self.callback(self.index,[self.pos().x(),self.pos().y()])


class ImageView(QGraphicsView):
    """Просмотр без ресемплинга научных данных, с зумом и вводом xy мышью."""
    clicked=Signal(float,float)
    undoPoint=Signal()

    def __init__(self) -> None:
        """Настроить сцену и привязку увеличения к положению курсора."""
        super().__init__();self.setScene(QGraphicsScene(self));self.mode='pan'
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setBackgroundBrush(QColor('#202b34'));self.panning=False;self.last_pos=None

    def wheelEvent(self,event: QWheelEvent) -> None:
        """Изменить только преобразование вида, сохранив исходные пиксели."""
        factor=1.2 if event.angleDelta().y()>0 else 1/1.2
        if .04<self.transform().m11()*factor<40:self.scale(factor,factor)
        event.accept()

    def mousePressEvent(self,event: QMouseEvent) -> None:
        """Разделить перемещение, отмену последней точки и научную разметку."""
        if event.button()==Qt.MouseButton.MiddleButton:
            self.panning=True;self.last_pos=event.position();self.setCursor(Qt.CursorShape.ClosedHandCursor);event.accept();return
        if event.button()==Qt.MouseButton.RightButton:
            self.undoPoint.emit();event.accept();return
        if self.mode!='pan' and event.button()==Qt.MouseButton.LeftButton:
            item=self.itemAt(event.position().toPoint())
            if isinstance(item,ControlPoint):super().mousePressEvent(event);return
            p=self.mapToScene(event.position().toPoint());self.clicked.emit(p.x(),p.y());event.accept();return
        super().mousePressEvent(event)

    def mouseMoveEvent(self,event: QMouseEvent) -> None:
        """Перемещать вид средней кнопкой, в том числе в режиме разметки."""
        if self.panning:
            delta=event.position()-self.last_pos;self.last_pos=event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-round(delta.y()))
            event.accept();return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event: QMouseEvent) -> None:
        """Закончить перемещение и восстановить указатель мыши."""
        if event.button()==Qt.MouseButton.MiddleButton:
            self.panning=False;self.unsetCursor();event.accept();return
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    """Основной SEM-редактор с сохранением геометрии и связанным пакетным окном."""

    def __init__(self,autoload: bool=True,settings: ApplicationSettings|None=None) -> None:
        """Собрать прежний редактор и восстановить только настройки интерфейса."""
        super().__init__();self.setWindowTitle('WC Analysis — толщина крупнозернистого слоя')
        self.settings=settings or ApplicationSettings()
        # Шрифт с кириллицей доступен и в Windows, и в headless-проверке Qt.
        fontfile=Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'
        fontid=QFontDatabase.addApplicationFont(str(fontfile))
        families=QFontDatabase.applicationFontFamilies(fontid)
        if families:QApplication.instance().setFont(QFont(families[0],9))
        self.resize(1450,960);self.project=None;self.worker=None;self.points=[];self.surface_manual=False;self.batch_dialog=None
        self.neural_dialog=None
        root=QWidget();layout=QVBoxLayout(root);self.setCentralWidget(root)
        title=QLabel('WC ANALYSIS  ·  Толщина крупнозернистого слоя')
        title.setStyleSheet('font-size:21px;font-weight:600;color:#244b76;padding:8px')
        layout.addWidget(title)
        toolbar=QHBoxLayout();layout.addLayout(toolbar)
        self.open_button=self._button(toolbar,'Загрузить снимок',self.open_image)
        self.project_button=self._button(toolbar,'Открыть проект',self.open_project)
        self.analyze_button=self._button(toolbar,'Найти границы',self.analyze);self.analyze_button.setObjectName('primaryAction')
        self.save_button=self._button(toolbar,'Сохранить проект',self.save_project)
        self.export_button=self._button(toolbar,'Экспорт снимка',self.export);self.export_button.setObjectName('exportAction')
        self.batch_button=self._button(toolbar,'Пакетная обработка',self.open_batch)
        toolbar.addStretch();self._button(toolbar,'Вписать изображение',self.fit)
        self.status_banner=QLabel('Загрузите снимок → проверьте длину линейки → найдите и проверьте границы.')
        self.status_banner.setWordWrap(True);self.status_banner.setObjectName('statusBanner');layout.addWidget(self.status_banner)
        splitter=QSplitter();self.main_splitter=splitter;layout.addWidget(splitter,1)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(310);scroll.setMaximumWidth(400)
        side=QWidget();self.sidebar=side;panel=QVBoxLayout(side);scroll.setWidget(side);splitter.addWidget(scroll)
        calbox=QGroupBox('1. Масштаб снимка');calform=QFormLayout(calbox);calform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.scale_length=QDoubleSpinBox();self.scale_length.setRange(0,1e6);self.scale_length.setDecimals(3)
        self.scale_length.setSpecialValueText('Укажите номинал');self.scale_length.setValue(self.settings.default_scale_um)
        self.scale_length.valueChanged.connect(self.calibration_changed)
        calform.addRow('Подпись линейки, мкм',self.scale_length)
        self.scale_label=QLabel('Не определён');self.scale_label.setWordWrap(True);calform.addRow(self.scale_label)
        self.scale_confirm=QCheckBox('Линейка и номинал проверены');self.scale_confirm.toggled.connect(self.confirm_scale)
        calform.addRow(self.scale_confirm);panel.addWidget(calbox)
        params=QGroupBox('2. Поиск и измерение');form=QFormLayout(params);form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.orientation=QComboBox()
        for key in ('AUTO','LEFT','RIGHT','TOP','BOTTOM'):self.orientation.addItem(SIDE_LABELS[key],key)
        self.orientation.currentIndexChanged.connect(self.orientation_changed)
        form.addRow('Тёмная область',self.orientation)
        self.orientation_label=QLabel('Сторона не определена');self.orientation_label.setWordWrap(True);form.addRow(self.orientation_label)
        self.segmentation_mode=QComboBox();self.segmentation_mode.addItem('Текстурный (прежний)','texture')
        self.segmentation_mode.addItem('U-Net · экспериментальный','neural');form.addRow('Поиск границы',self.segmentation_mode)
        default_model=Path(__file__).parent/'models'/'WC_references_v2_refined.wcmodel.npz'
        if not default_model.exists():default_model=default_model.with_name('WC_references_v2.wcmodel.npz')
        if not default_model.exists():default_model=default_model.with_name('D4_experimental.wcmodel.npz')
        self.model_file=QLineEdit(str(self.settings.value('neural/model_path',str(default_model) if default_model.exists() else '')))
        self.model_file.setPlaceholderText('Обученная модель *.wcmodel.npz');form.addRow('Модель U-Net',self.model_file)
        model_buttons=QHBoxLayout();self._button(model_buttons,'Выбрать модель',self.choose_neural_model)
        self.training_button=self._button(model_buttons,'Разметка и обучение',self.open_neural_training);form.addRow(model_buttons)
        self.neural_device=QComboBox()
        for label,key in [('Авто: CUDA / CPU','auto'),('NVIDIA CUDA','cuda'),('CPU','cpu')]:self.neural_device.addItem(label,key)
        form.addRow('Устройство сети',self.neural_device)
        self.bottom=QSpinBox();self.bottom.setRange(32,100000);self.bottom.setValue(844)
        form.addRow('Нижняя строка, px',self.bottom)
        self.full_image_button=QPushButton('Найти по всему снимку');self.full_image_button.clicked.connect(self.analyze_full_structure)
        form.addRow(self.full_image_button)
        self.sensitivity=QDoubleSpinBox();self.sensitivity.setRange(.25,4);self.sensitivity.setSingleStep(.25);self.sensitivity.setValue(1)
        form.addRow('Чувствительность',self.sensitivity)
        tip=QLabel('Надписи исключаются точечно. Чувствительность задаёт ширину поиска около ручного ориентира в классическом режиме.')
        tip.setWordWrap(True);form.addRow(tip)
        self.step=QDoubleSpinBox();self.step.setRange(.5,10000);self.step.setValue(20);self.step.setSuffix(' px')
        form.addRow('Шаг по дуге',self.step);self.step.valueChanged.connect(self.recalculate)
        self.method=QComboBox();self.method.addItem('Кратчайшее G → S','euclidean');self.method.addItem('Нормаль S → G','normal')
        form.addRow('Метод',self.method);self.method.currentIndexChanged.connect(self.recalculate)
        self.normal_window=QDoubleSpinBox();self.normal_window.setRange(1,500);self.normal_window.setValue(15);self.normal_window.setSuffix(' px')
        form.addRow('Окно касательной',self.normal_window);self.normal_window.valueChanged.connect(self.recalculate)
        panel.addWidget(params)
        editbox=QGroupBox('3. Исправление границ');editform=QVBoxLayout(editbox)
        self.mode=QComboBox()
        for label,key in [('Перемещение','pan'),('Ориентир G → уточнение','guide'),('Правка S (красная)','surface'),
                          ('Правка G (синяя)','inner'),('Полная свободная кривая G','inner_curve'),('Масштаб: 2 точки','scale'),('Исключить прямоугольник','exclude'),('Проверка измерения','inspect')]:
            self.mode.addItem(label,key)
        self.mode.currentIndexChanged.connect(self.mode_changed);editform.addWidget(self.mode)
        self.apply_button=QPushButton('Применить точки');self.apply_button.clicked.connect(self.apply_points);editform.addWidget(self.apply_button)
        self._button(editform,'Убрать выбранные точки',self.clear_points)
        self._button(editform,'Сбросить ориентир и пересчитать',self.clear_guide)
        self._button(editform,'Очистить исключения',self.clear_exclusions)
        self.mode_help=QLabel('Колёсико — увеличение; средняя кнопка — перемещение.');self.mode_help.setWordWrap(True);editform.addWidget(self.mode_help)
        panel.addWidget(editbox)
        self.review=QCheckBox('Все границы проверены мной');self.review.toggled.connect(self.confirm_boundaries);panel.addWidget(self.review)
        self.independent=QCheckBox('Независимость обоснована')
        self.independent.setToolTip('Не включайте для обычных соседних измерений одного поля. Без обоснования p-value не применим.')
        self.independent.toggled.connect(self.independence_changed);panel.addWidget(self.independent)
        self.status_text=QTextEdit();self.status_text.setReadOnly(True);self.status_text.setMinimumHeight(190);panel.addWidget(self.status_text,1)
        self.tabs=QTabWidget();splitter.addWidget(self.tabs);splitter.setSizes([330,1100])
        self.view=ImageView();self.view.clicked.connect(self.add_point);self.view.undoPoint.connect(self.undo_point)
        self.tabs.addTab(self.view,'SEM и границы')
        self.hist_page=QWidget();self.hist_layout=QVBoxLayout(self.hist_page);self.tabs.addTab(self.hist_page,'Распределение')
        self.table=QTableWidget();self.tabs.addTab(self.table,'Статистика и параметры')
        self.statusBar().showMessage('Исходное изображение не изменяется. Автоматическая граница требует проверки.')
        apply_theme(self)
        geometry=self.settings.value('main/geometry')
        if isinstance(geometry,QByteArray):self.restoreGeometry(geometry)
        saved_size=self.settings.value('main/size')
        if isinstance(saved_size,QSize) and saved_size.isValid():self.resize(saved_size)
        split_state=self.settings.value('main/splitter')
        if isinstance(split_state,QByteArray):self.main_splitter.restoreState(split_state)
        if autoload:
            candidate=Path(__file__).with_name('R-2.tif')
            if candidate.exists():self.load_image(candidate)

    def _button(self,layout: QLayout,label: str,callback: Callable[...,object]) -> QPushButton:
        """Добавить кнопку действия с единым подключением сигнала clicked."""
        button=QPushButton(label);button.clicked.connect(callback);layout.addWidget(button);return button

    def error(self,exc: Exception|str) -> None:
        """Показать причину отказа, не заменяя неудачный расчёт числами."""
        QMessageBox.warning(self,'Ошибка',str(exc))

    def open_image(self) -> None:
        """Выбрать снимок в последней папке файловых диалогов."""
        path,_=QFileDialog.getOpenFileName(self,'SEM-изображение',self.settings.last_folder,'Изображения (*.tif *.tiff *.png *.jpg *.bmp)')
        if path:self.load_image(path)

    def load_image(self,path: str|Path) -> None:
        """Открыть новый проект с отдельной неподтверждённой калибровкой."""
        try:
            p=Project.open(path,length_um=self.settings.default_scale_um);self.project=p;self.surface_manual=False;self.points=[]
            self.settings.set_value('files/last_folder',str(Path(path).resolve().parent))
            self.sync_controls();self.set_image();self.update_results();self.fit()
        except Exception as exc:self.error(exc)

    def sync_controls(self) -> None:
        """Отобразить параметры проекта без повторного вызова их обработчиков."""
        p=self.project
        controls=[self.bottom,self.sensitivity,self.step,self.method,self.normal_window,self.scale_length,self.scale_confirm,self.review,self.independent,self.orientation,
                  self.segmentation_mode,self.model_file,self.neural_device]
        for c in controls:c.blockSignals(True)
        self.bottom.setMaximum(p.footer_limit or p.gray.shape[0]);self.bottom.setValue(p.bottom)
        self.orientation.setCurrentIndex(self.orientation.findData(p.orientation))
        self.sensitivity.setValue(p.sensitivity);self.step.setValue(p.step)
        self.method.setCurrentIndex(self.method.findData(p.method));self.normal_window.setValue(p.normal_window)
        self.scale_length.setValue((p.calibration.length_um or 0) if p.calibration else (p.scale_length_hint or 0))
        self.scale_confirm.setChecked(bool(p.calibration and p.calibration.confirmed))
        self.review.setChecked(p.boundaries_reviewed);self.independent.setChecked(p.independent)
        self.segmentation_mode.setCurrentIndex(self.segmentation_mode.findData(p.segmentation_backend))
        if p.model_path:self.model_file.setText(p.model_path)
        self.neural_device.setCurrentIndex(self.neural_device.findData(p.neural_device))
        for c in controls:c.blockSignals(False)

    def set_image(self) -> None:
        """Показать копию яркостей; оригинал и рабочая float32-матрица неизменны."""
        img=as_uint8(self.project.gray);h,w=img.shape
        q=QImage(img.data,w,h,w,QImage.Format.Format_Grayscale8).copy()
        self.view.scene().clear();self.view.scene().addPixmap(QPixmap.fromImage(q))
        self.view.scene().setSceneRect(QRectF(-.5,-.5,w,h));self.redraw()

    def fit(self) -> None:
        """Вписать полный кадр с сохранением отношения сторон."""
        if self.project:self.view.fitInView(self.view.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)

    def _path(self,points: Sequence[Sequence[float]]|NDArray,color: str,width: float=1.4) -> None:
        """Добавить полилинию в исходных xy с постоянной толщиной штриха."""
        if len(points)<2:return
        path=QPainterPath(QPointF(*points[0]))
        for point in points[1:]:path.lineTo(QPointF(*point))
        pen=QPen(QColor(color),width);pen.setCosmetic(True)
        self.view.scene().addPath(path,pen)

    def redraw(self) -> None:
        """Обновить контуры и точные отрезки P–Q, не сбрасывая зум оператора."""
        if not self.project:return
        p=self.project;scene=self.view.scene()
        # Сохраняем только исходный pixmap, чтобы зум не сбрасывался.
        for item in list(scene.items()):
            if item.type()!=7:scene.removeItem(item)  # QGraphicsPixmapItem.Type
        if len(p.surface)>1 and len(p.inner)>1:
            poly=QPolygonF([QPointF(*v) for v in np.vstack([p.surface,p.inner[::-1]])])
            scene.addPolygon(poly,QPen(Qt.PenStyle.NoPen),QColor(0,200,255,42))
            self._path(p.surface,'red');self._path(p.inner,'dodgerblue')
        for i,row in enumerate(p.rows):
            pen=QPen(QColor('lime'),.8);pen.setCosmetic(True)
            scene.addLine(row['p_x'],row['p_y'],row['q_x'],row['q_y'],pen)
            if i%max(1,len(p.rows)//7)==0:
                text=scene.addSimpleText(f"{row['distance_px']*(p.display_k if p.display_k else 1):.2f} {'мкм' if p.display_k else 'px'}")
                text.setFont(self.font())
                text.setBrush(QColor('yellow'));text.setPos((row['p_x']+row['q_x'])/2,(row['p_y']+row['q_y'])/2)
                text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        for x0,y0,x1,y1 in p.rectangles:
            scene.addRect(QRectF(QPointF(x0,y0),QPointF(x1,y1)).normalized(),QPen(QColor('orange')),QColor(255,165,0,65))
        h,w=p.gray.shape
        scene.addRect(0,p.bottom,w,h-p.bottom,QPen(Qt.PenStyle.NoPen),QColor(255,165,0,35))
        if p.calibration:self._path(p.calibration.points,'yellow',3)
        if p.anchors:self._path(p.anchors,'orange',1)
        for i,point in enumerate(self.points):scene.addItem(ControlPoint(point,i,self.move_point))
        self._path(self.points,'orange',1)

    def mode_changed(self) -> None:
        """Переключить режим разметки и пояснить ожидаемый ввод точек."""
        self.points=[];key=self.mode.currentData();self.view.mode=key
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if key=='pan' else QGraphicsView.DragMode.NoDrag)
        tips={'guide':'Точки вдоль ожидаемой G; «Применить» уточняет текстурой.',
              'surface':'Новый участок красной S: вдоль y для боковых сторон, вдоль x для верхней/нижней.',
              'inner':'Новый участок синей G: вдоль y для боковых сторон, вдоль x для верхней/нижней.',
              'inner_curve':'Полная G: укажите точки по порядку от одного продольного края ROI до другого; выступы и обратные участки сохраняются.',
              'scale':'Два конца линейки, затем «Применить точки».',
              'exclude':'Два угла прямоугольника; исключение применяется сразу.',
              'inspect':'Щелчок около зелёного отрезка показывает его точные концы.'}
        self.mode_help.setText(tips.get(key,'Колёсико — увеличение; средняя кнопка — перемещение.'))
        self.redraw()

    def add_point(self,x: float,y: float) -> None:
        """Добавить точку в пределах кадра и ROI либо измерить выбранный отрезок."""
        if not self.project:return
        h,w=self.project.gray.shape
        if not 0<=x<w or not 0<=y<h:return
        key=self.mode.currentData()
        if key=='inspect':self.inspect(x,y);return
        if key=='pan':return
        if key in ('surface','inner','inner_curve','guide') and y>=self.project.bottom:
            self.statusBar().showMessage('Точка за пределами ROI. Измените ROI и выполните анализ.');return
        self.points.append([float(x),float(y)])
        if key=='scale' and len(self.points)>2:self.points=self.points[-2:]
        if key=='exclude' and len(self.points)==2:
            a,b=self.points;self.project.rectangles.append([min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1])])
            self.points=[];self.invalidate();self.recalculate()
        self.redraw()

    def move_point(self,index: int,point: list[float]) -> None:
        """Ограничить перемещение опорной точки размерами исходного изображения."""
        h,w=self.project.gray.shape
        self.points[index]=[float(np.clip(point[0],0,w-1)),float(np.clip(point[1],0,h-1))]

    def undo_point(self) -> None:
        """Отменить последнюю ещё не применённую точку мыши."""
        if self.points:self.points.pop();self.redraw()

    def clear_points(self) -> None:
        """Убрать временные точки, сохранив уже принятые контуры."""
        self.points=[]
        self.redraw()

    def clear_guide(self) -> None:
        """Повторить поиск G без пользовательского коридора, сохранив S."""
        if self.project:
            self.points=[];self.analyze(use_surface=True,anchors=[])

    def clear_exclusions(self) -> None:
        """Удалить ручные исключения и пересчитать допустимые отрезки."""
        if self.project:
            self.project.rectangles=[];self.invalidate();self.recalculate();self.redraw()

    def invalidate(self) -> None:
        """Снять ручное подтверждение после изменения научной разметки."""
        self.project.boundaries_reviewed=False
        self.review.blockSignals(True);self.review.setChecked(False);self.review.blockSignals(False)

    def apply_points(self) -> None:
        """Принять масштаб, уточнить ориентир или локально исправить контур.

        Правка, приводящая к пересечению S и G, откатывается; такая геометрия
        не описывает положительную толщину слоя. Само действие не подтверждает
        достоверность границ от имени пользователя.
        """
        if not self.project:return
        try:
            key=self.mode.currentData();points=np.asarray(self.points,float)
            if len(points)<2:raise ValueError('Нужны минимум две точки.')
            if key=='scale':
                if len(points)!=2:raise ValueError('Для линейки нужны ровно две точки.')
                cal=Calibration(points.tolist(),self.scale_length.value() or None,'manual',False);_=cal.length_px
                self.project.calibration=cal;self.scale_confirm.setChecked(False);self.points=[];self.update_results();return
            if key=='guide':
                anchors=points.tolist();self.points=[];self.analyze(use_surface=True,anchors=anchors);return
            if key not in ('surface','inner','inner_curve'):return
            p=self.project
            existing=p.surface if key=='surface' else p.inner
            contour=points.copy() if key=='inner_curve' else edit_contour(existing,points,p.frame)
            if key=='inner_curve' and p.frame.to_canonical(contour)[0,1]>p.frame.to_canonical(contour)[-1,1]:
                contour=contour[::-1].copy()
            old=existing.copy()
            old_representation=p.diagnostics.get('boundary_representation')
            if key=='inner_curve':
                from measurements import check_simple_polyline
                check_simple_polyline(contour);p.diagnostics['boundary_representation']='polyline'
            if key=='surface':p.surface=contour
            else:p.inner=contour
            try:
                if len(p.surface)>1 and len(p.inner)>1:p.remeasure()
            except Exception:
                if key=='surface':p.surface=old
                else:p.inner=old
                if old_representation is None:p.diagnostics.pop('boundary_representation',None)
                else:p.diagnostics['boundary_representation']=old_representation
                raise
            if key=='surface':self.surface_manual=True
            p.manual_edits.append({'kind':key,'points_original_xy':points.tolist(),'orientation':p.resolved_orientation})
            self.invalidate();self.points=[];self.update_results()
        except Exception as exc:self.error(exc)

    def analyze(self,checked: bool=False,use_surface: bool|None=None,anchors: list[list[float]]|None=None,*,full_structure: bool=False) -> None:
        """Запустить анализ копии проекта с выбранными параметрами ROI и QA."""
        if not self.project:return
        if self.worker and self.worker.isRunning():return
        snapshot=copy.deepcopy(self.project)
        if anchors is not None:snapshot.anchors=anchors
        snapshot.bottom=self.bottom.value();snapshot.sensitivity=self.sensitivity.value()
        if full_structure:snapshot.configure_full_structure();use_surface=False
        snapshot.validation_config=self.settings.validation
        snapshot.orientation=self.orientation.currentData()
        snapshot.segmentation_backend=self.segmentation_mode.currentData()
        snapshot.model_path=self.model_file.text().strip() or None;snapshot.neural_device=self.neural_device.currentData()
        snapshot.step=self.step.value();snapshot.method=self.method.currentData();snapshot.normal_window=self.normal_window.value()
        if use_surface is None:use_surface=self.surface_manual
        if use_surface and len(snapshot.surface)>1:
            cs=snapshot.frame.to_canonical(snapshot.surface)
            if cs[:,1].min()>1 or cs[:,1].max()<snapshot.frame.canonical_shape[0]-2:
                self.error('Ручная поверхность не покрывает новую ROI. Дополните контур до продольных краёв.');return
        self.worker=AnalysisWorker(snapshot,use_surface,self)
        self.worker.succeeded.connect(self.analysis_done);self.worker.failed.connect(self.analysis_failed)
        self.worker.finished.connect(lambda:self.set_busy(False))
        self.set_busy(True);self.statusBar().showMessage('Анализ в фоновом потоке…');self.worker.start()

    def analyze_full_structure(self) -> None:
        """Повторно найти контуры по всей видимой структуре без старой обрезки."""
        self.analyze(use_surface=False,full_structure=True)

    def set_busy(self,busy: bool) -> None:
        """Исключить конкурирующие правки интерфейса во время рабочего потока."""
        self.sidebar.setEnabled(not busy)
        for control in (self.open_button,self.project_button,self.analyze_button,self.save_button,self.export_button,
                        self.apply_button,self.mode,self.bottom,self.sensitivity,self.step,self.method,self.normal_window,
                        self.review,self.scale_confirm,self.scale_length,self.independent,self.view):control.setEnabled(not busy)
        self.batch_button.setEnabled(not busy)

    def analysis_done(self,project: Project) -> None:
        """Принять завершённый проект и показать предупреждения контроля."""
        self.project=project;self.sync_controls();self.update_results()
        self.statusBar().showMessage('Анализ завершён. Проверьте положение обеих границ.')

    def analysis_failed(self,message: str) -> None:
        """Сохранить прежний проект и явно сообщить о неудачном анализе."""
        self.statusBar().showMessage('Анализ не выполнен. Требуется ручная проверка.');self.error(message)

    def recalculate(self,*args: object) -> None:
        """Пересчитать расстояния при смене шага, метода или окна нормали."""
        if not self.project:return
        p=self.project;p.step=self.step.value();p.method=self.method.currentData();p.normal_window=self.normal_window.value()
        try:
            if len(p.surface)>1 and len(p.inner)>1:p.remeasure()
            self.update_results()
        except Exception as exc:
            p.rows=[];self.update_results();self.error(exc)

    def calibration_changed(self,*args: object) -> None:
        """Изменение номинала отменяет согласие с прежним коэффициентом k."""
        if self.project:
            self.project.scale_length_hint=self.scale_length.value() or None
            if self.project.calibration:
                self.project.calibration.set_nominal(self.project.scale_length_hint)
                self.scale_confirm.blockSignals(True);self.scale_confirm.setChecked(self.project.calibration.confirmed);self.scale_confirm.blockSignals(False)
            self.update_results()

    def confirm_scale(self,checked: bool) -> None:
        """Явно подтвердить оператором номинал и два существующих конца линейки."""
        if not self.project:return
        if checked and (self.project.calibration is None or self.project.calibration.length_um is None):
            self.scale_confirm.blockSignals(True);self.scale_confirm.setChecked(False);self.scale_confirm.blockSignals(False)
            self.error('Сначала задайте концы линейки и её физическую длину в мкм.');return
        if self.project.calibration:
            self.project.calibration.confirmed=checked;self.project.calibration.nominal_confirmed=checked
        self.update_results()

    def confirm_boundaries(self,checked: bool) -> None:
        """Ручное подтверждение границ возможно только после успешного расчёта."""
        if not self.project:return
        if checked and not self.project.rows:
            self.review.blockSignals(True);self.review.setChecked(False);self.review.blockSignals(False)
            self.error('Сначала постройте обе границы и выполните измерения.');return
        self.project.boundaries_reviewed=checked;self.update_results()

    def independence_changed(self,checked: bool) -> None:
        """Сохранить отдельное научное допущение для интерпретации χ² p-value."""
        if self.project:self.project.independent=checked;self.update_results()

    def _replace_plot(self,layout: QVBoxLayout,fig: Figure) -> None:
        """Обновить индивидуальный холст, освобождая прежние Qt-виджеты."""
        while layout.count():
            item=layout.takeAt(0);widget=item.widget()
            if widget:
                if isinstance(widget,FigureCanvasQTAgg):widget.figure.clear()
                widget.deleteLater()
        canvas=FigureCanvasQTAgg(fig);layout.addWidget(NavigationToolbar2QT(canvas,self));layout.addWidget(canvas);canvas.draw_idle()

    def update_results(self) -> None:
        """Согласовать разметку, единицы, статистику, графики и пакетную таблицу."""
        if not self.project:return
        p=self.project
        if p.rows:p.check_quality(self.settings.validation)
        self.redraw()
        if p.calibration and p.calibration.length_um is not None:
            mode='Подтверждён пользователем' if p.k else ('Автокалибровка · предварительно' if p.display_k else 'Кандидат, результаты пока в px')
            self.scale_label.setText(f"k = {p.calibration.um_per_px:.7f} мкм/px\n"+mode)
        elif p.calibration:
            self.scale_label.setText(f'Кандидат: {p.calibration.length_px:.2f} px. Укажите номинал (например, 50 мкм).')
        else:self.scale_label.setText('Масштаб неизвестен. Укажите две точки и номинал.')
        self.orientation_label.setText('Определено: '+SIDE_LABELS.get(p.detected_orientation,'неоднозначно')+
                                       ('; ручной выбор: '+SIDE_LABELS[p.orientation] if p.orientation!='AUTO' else ''))
        notes=[p.status,*p.statuses,*p.warnings,'Соседние измерения могут быть статистически зависимы.']
        if p.quality_report:notes.extend(p.quality_report.warnings)
        endpoints=sum(r['endpoint'] for r in p.rows)
        if endpoints:notes.append(f'Ближайшая точка на конце S: {endpoints}; возможен краевой эффект поля зрения.')
        self.status_text.setPlainText('\n\n'.join(notes))
        self.status_banner.setText(p.status+f'  ·  Измерений: {len(p.rows)}  ·  Единицы: '+('мкм' if p.display_k else 'px'))
        fits=fit_distributions(p.values(preview=True),p.independent) if p.rows else []
        self._replace_plot(self.hist_layout,histogram_figure(p.values(preview=True),p.display_k,fits,p.status))
        entries=[['Статус',p.status]]
        if p.rows:
            for key,value in summarize(p.values(preview=True)).items():
                entries.append([SUMMARY_LABELS[key],f'{value:.6g}' if value is not None else 'Не определено'])
            entries.append(['Единицы','мкм' if p.display_k else 'px'])
        for f in fits:
            name=MODEL_LABELS[f['name']];unit='мкм' if p.display_k else 'px'
            for parameter in distribution_parameters(f,unit):
                entries.append([name+' · '+parameter['symbol'],f"{parameter['value']:.6g} {parameter['unit']}\n"+parameter['description']])
            if not f.get('parameters'):entries.append([name,'Подгонка не определена'])
            entries.extend([[name+' · χ² / df / p',f"{f.get('chi2')} / {f.get('df')} / {f.get('p_value')}"],
                            [name+' · примечания','\n'.join(f['warnings'])]])
        self.table.setColumnCount(2);self.table.setRowCount(len(entries));self.table.setHorizontalHeaderLabels(['Показатель','Значение'])
        for i,row in enumerate(entries):
            for j,value in enumerate(row):
                item=QTableWidgetItem(value);item.setFlags(item.flags()&~Qt.ItemFlag.ItemIsEditable);self.table.setItem(i,j,item)
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch);self.table.resizeRowsToContents()
        if self.batch_dialog:self.batch_dialog.update_project(p)

    def open_batch(self) -> None:
        """Показать единое пакетное окно, связанное с этим редактором."""
        if self.batch_dialog is None:
            from batch_ui import BatchDialog
            self.batch_dialog=BatchDialog(self,settings=self.settings)
            self.batch_dialog.projectActivated.connect(self.activate_batch_project)
        self.batch_dialog.update_plot();self.batch_dialog.show();self.batch_dialog.raise_()

    def choose_neural_model(self) -> None:
        """Выбрать локальные численные веса, не заменяя текущие измерения."""
        path,_=QFileDialog.getOpenFileName(self,'Модель WC U-Net',str(Path(__file__).parent/'models'),'WC model (*.wcmodel.npz)')
        if path:self.set_neural_model(path)

    def set_neural_model(self,path: str) -> None:
        """Выбрать сеть для следующего анализа; ручные подтверждения не включать."""
        self.model_file.setText(path);self.segmentation_mode.setCurrentIndex(self.segmentation_mode.findData('neural'))
        self.settings.set_value('neural/model_path',path)
        self.statusBar().showMessage('Модель выбрана. Запустите анализ; результаты непроверенной сети предварительные.')

    def open_neural_training(self) -> None:
        """Открыть управление разметками в составе основного приложения."""
        from neural_ui import NeuralTrainingDialog
        if self.neural_dialog is None:
            self.neural_dialog=NeuralTrainingDialog(self.settings,self.project,self)
            self.neural_dialog.projectImported.connect(self.activate_batch_project)
            self.neural_dialog.modelSelected.connect(self.set_neural_model)
        else:self.neural_dialog.project=self.project
        self.neural_dialog.refresh_count();self.neural_dialog.show();self.neural_dialog.raise_()

    def activate_batch_project(self,project: Project) -> None:
        """Открыть выбранное поле пакета для обычной ручной правки S/G."""
        self.project=project;self.surface_manual=any(edit.get('kind')=='surface' for edit in project.manual_edits);self.points=[]
        self.sync_controls();self.set_image();self.update_results();self.fit()

    def orientation_changed(self,*args: object) -> None:
        """Сбросить устаревшие контуры при смене стороны внешнего фона."""
        if not self.project:return
        p=self.project;p.orientation=self.orientation.currentData()
        p.surface=np.empty((0,2));p.inner=np.empty((0,2));p.rows=[];p.anchors=[]
        self.points=[];self.surface_manual=False;self.invalidate()
        p.warnings=['Сторона изменена. Выполните анализ или задайте контуры вручную.']
        self.update_results()

    def inspect(self,x: float,y: float) -> None:
        """Найти ближайший к щелчку отрезок и показать сохранённые P, Q, d."""
        if not self.project.rows:return
        point=np.array([x,y]);best=None;dist=np.inf
        for r in self.project.rows:
            a=np.array([r['p_x'],r['p_y']]);b=np.array([r['q_x'],r['q_y']]);v=b-a
            q=a+np.clip(np.dot(point-a,v)/np.dot(v,v),0,1)*v
            d=np.linalg.norm(point-q)
            if d<dist:dist=d;best=r
        r=best;p=self.project
        self.statusBar().showMessage(f"P=({r['p_x']:.3f}; {r['p_y']:.3f}), Q=({r['q_x']:.3f}; {r['q_y']:.3f}); d={r['distance_px']:.4f} px"+
                                     (f" = {r['distance_px']*p.display_k:.4f} мкм" if p.display_k else ' (масштаб не подтверждён)'))

    def save_project(self) -> None:
        """Сохранить воспроизводимый JSON по явному действию оператора."""
        if not self.project:return
        path,_=QFileDialog.getSaveFileName(self,'Сохранить проект',str(Path(self.settings.last_folder)/'project.json'),'Проект (*.json)')
        if path:
            try:self.project.save(path);self.statusBar().showMessage(f'Проект сохранён: {path}')
            except Exception as exc:self.error(exc)

    def open_project(self) -> None:
        """Восстановить проект с проверкой SHA-256 соответствующего исходника."""
        path,_=QFileDialog.getOpenFileName(self,'Открыть проект',self.settings.last_folder,'Проект (*.json)')
        if path:
            try:
                p=Project.restore(path);self.project=p;self.surface_manual=True;self.points=[]
                self.settings.set_value('files/last_folder',str(Path(path).parent))
                self.sync_controls();self.set_image();self.update_results();self.fit()
            except Exception as exc:self.error(exc)

    def export(self) -> None:
        """Экспортировать локальные результаты с единицами и полным статусом."""
        if not self.project:return
        directory=QFileDialog.getExistingDirectory(self,'Папка экспорта',self.settings.last_folder)
        if directory:
            try:
                out=export_results(self.project,directory)
                self.settings.set_value('files/last_folder',directory)
                self.statusBar().showMessage(f'Экспорт сохранён: {out}. {self.project.status}')
            except Exception as exc:self.error(exc)

    def closeEvent(self,event: QCloseEvent) -> None:
        """Сохранить QSettings после окончания расчётов, не меняя результаты."""
        if self.batch_dialog and self.batch_dialog.worker and self.batch_dialog.worker.isRunning():
            self.statusBar().showMessage('Дождитесь завершения пакетного анализа перед закрытием.');event.ignore();return
        if self.worker and self.worker.isRunning():
            self.statusBar().showMessage('Дождитесь окончания анализа перед закрытием.');event.ignore();return
        if self.neural_dialog and self.neural_dialog.worker and self.neural_dialog.worker.isRunning():
            self.statusBar().showMessage('Остановите обучение и дождитесь завершения рабочего потока.');event.ignore();return
        self.settings.set_value('main/geometry',self.saveGeometry())
        self.settings.set_value('main/size',self.size())
        self.settings.set_value('main/splitter',self.main_splitter.saveState())
        if self.batch_dialog:self.batch_dialog.save_settings()
        self.settings.sync()
        super().closeEvent(event)
