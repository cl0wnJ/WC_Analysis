"""Пакетное рабочее окно: таблица, отдельные научные холсты и автопроверка.

Сортировка не меняет соответствие строк проектам: идентичность задаётся полным
путём в Qt.UserRole. Галочки у файлов управляют сравнением, выделение строк —
ручным подтверждением и открытием в основном редакторе.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from collections.abc import Sequence,Callable

from PySide6.QtCore import Signal,QThread,Qt,QByteArray,QTimer,QSize
from PySide6.QtGui import QColor,QCloseEvent,QShowEvent
from matplotlib.figure import Figure
from PySide6.QtWidgets import (QAbstractItemView,QCheckBox,QComboBox,QDialog,QDoubleSpinBox,
    QFileDialog,QFormLayout,QHBoxLayout,QHeaderView,QLabel,QLineEdit,QMessageBox,
    QPushButton,QSpinBox,QSplitter,QTabWidget,QTableWidget,QTableWidgetItem,
    QTextEdit,QVBoxLayout,QWidget,QDialogButtonBox)

from app_settings import ApplicationSettings,DEFAULT_SCALE_BAR_UM
from batch_analysis import (BatchItem,collect_images,analyze_batch,comparison_record,
                            export_batch,restore_batch,confirm_selected_results)
from orientation import SIDE_LABELS
from plot_widgets import PlotPanel
from quality_control import ValidationConfig,AUTO_PASSED,NEEDS_REVIEW,USER_CONFIRMED
from statistics import fit_distributions,distribution_parameters,MODEL_LABELS
from visualization import comparison_thickness_figure,distributions_figure,histogram_figure
from batch_analysis import apply_nominal_length
from workflow import Project
from ui_widgets import (SafeComboBox as QComboBox,SafeSpinBox as QSpinBox,
                        SafeDoubleSpinBox as QDoubleSpinBox,SafeTabWidget as QTabWidget,apply_theme)

PATH_ROLE=Qt.ItemDataRole.UserRole
SORT_ROLE=Qt.ItemDataRole.UserRole+1


class NumericItem(QTableWidgetItem):
    """Числовая сортировка без лексикографического порядка «100 перед 20»."""

    def __lt__(self,other: QTableWidgetItem) -> bool:
        """Сравнить хранимые числа, оставив отсутствующее значение пустым."""
        left=self.data(SORT_ROLE);right=other.data(SORT_ROLE)
        if left is None:return False
        if right is None:return True
        return float(left)<float(right)


class BatchWorker(QThread):
    """Фоновый расчёт, автопроверка и предварительный экспорт без работы с Qt UI."""

    progress=Signal(int,int,object)
    succeeded=Signal(object)
    failed=Signal(str)

    def __init__(self,paths: list[str],output: str,lengths: dict[str,float|None],
                 parent: QWidget|None=None,*,confirmed_nominals: set[str]|None=None,
                 existing_projects: dict[str,Project]|None=None,
                 validation_config: ValidationConfig|None=None,
                 segmentation_backend: str|None=None,model_path: str|None=None,neural_device: str='auto',
                 full_structure: bool=False) -> None:
        """Сохранить входы потока и отдельное согласие с номиналами линеек."""
        super().__init__(parent)
        self.paths=paths;self.output=output;self.lengths=lengths
        self.confirmed_nominals=confirmed_nominals or set()
        self.existing_projects=existing_projects or {}
        self.validation_config=validation_config
        self.segmentation_backend=segmentation_backend;self.model_path=model_path;self.neural_device=neural_device
        self.full_structure=full_structure

    def run(self) -> None:
        """Передать готовые проекты сигналами; ручные флаги никогда не включать."""
        try:
            result=analyze_batch(self.paths,self.output,self.lengths,
                callback=lambda i,n,item:self.progress.emit(i,n,item),
                confirmed_nominals=self.confirmed_nominals,
                existing_projects=self.existing_projects,
                validation_config=self.validation_config,segmentation_backend=self.segmentation_backend,
                model_path=self.model_path,neural_device=self.neural_device,full_structure=self.full_structure)
            self.succeeded.emit(result)
        except Exception as exc:self.failed.emit(f'{type(exc).__name__}: {exc}')


class BatchDialog(QDialog):
    """Один интерфейс для коллекций из 50+ SEM-полей и их индивидуальной проверки."""

    projectActivated=Signal(object)

    def __init__(self,parent: QWidget|None=None,settings: ApplicationSettings|None=None) -> None:
        """Собрать таблицу и три независимых графика в вертикальном QSplitter."""
        super().__init__(parent)
        self.settings=settings or getattr(parent,'settings',None) or ApplicationSettings()
        self.setWindowTitle('WC — пакетный анализ и сравнение')
        apply_theme(self)
        self.resize(1480,1000)
        self.items: list[BatchItem]=[]
        self.nominals: dict[str,float|None]={}
        self.worker: BatchWorker|None=None
        self.compare_paths: set[str]|None=None
        self._refreshing=False;self._plot_pending=False;self._closing=False
        self._parameter_cache: dict[tuple,list[dict]]={}
        self._columns_initialized=self.settings.boolean('batch/columns_initialized',False)
        layout=QVBoxLayout(self)
        title=QLabel('Пакетная обработка SEM');title.setStyleSheet('font-size:21px;font-weight:600;padding:6px;color:#244b76')
        layout.addWidget(title)

        buttons=QHBoxLayout();layout.addLayout(buttons)
        self.add_files_button=self.button(buttons,'Добавить TIFF',self.add_files)
        self.folder_button=self.button(buttons,'Добавить папку',self.add_folder)
        self.restore_button=self.button(buttons,'Открыть пакет',self.restore)
        self.run_button=self.button(buttons,'Анализировать пакет',self.start);self.run_button.setObjectName('primaryAction')
        self.inspect_button=self.button(buttons,'Открыть снимок',self.open_selected)
        self.export_button=self.button(buttons,'Экспорт данных пакета',self.export);self.export_button.setObjectName('exportAction')

        output_row=QHBoxLayout();layout.addLayout(output_row)
        output_row.addWidget(QLabel('Новая папка результатов:'))
        self.output=QLineEdit(str(Path(__file__).parent/'results/batch_v2'))
        output_row.addWidget(self.output)
        self.output_button=self.button(output_row,'Выбрать папку',self.choose_output)
        self.validation_button=self.button(output_row,'Параметры автопроверки',self.validation_options)

        algorithm_row=QHBoxLayout();layout.addLayout(algorithm_row)
        algorithm_row.addWidget(QLabel('Выделение G:'))
        self.segmentation_mode=QComboBox()
        for label,key in [('Параметры каждого проекта',None),('Текстурный (прежний)','texture'),('U-Net · экспериментальный','neural')]:
            self.segmentation_mode.addItem(label,key)
        algorithm_row.addWidget(self.segmentation_mode)
        default_model=Path(__file__).parent/'models'/'WC_references_v2_refined.wcmodel.npz'
        if not default_model.exists():default_model=default_model.with_name('WC_references_v2.wcmodel.npz')
        if not default_model.exists():default_model=default_model.with_name('D4_experimental.wcmodel.npz')
        self.model_file=QLineEdit(str(self.settings.value('neural/model_path',str(default_model) if default_model.exists() else '')))
        self.model_file.setPlaceholderText('Модель *.wcmodel.npz');algorithm_row.addWidget(self.model_file,1)
        self.model_button=self.button(algorithm_row,'Модель…',self.choose_model)
        self.neural_device=QComboBox()
        for label,key in [('Авто: CUDA / CPU','auto'),('CUDA','cuda'),('CPU','cpu')]:self.neural_device.addItem(label,key)
        algorithm_row.addWidget(self.neural_device)
        self.segmentation_mode.currentIndexChanged.connect(self.algorithm_changed)

        defaults=QHBoxLayout();layout.addLayout(defaults)
        defaults.addWidget(QLabel('Подпись линейки, мкм:'))
        self.default_scale=QDoubleSpinBox();self.default_scale.setRange(.001,1e6)
        self.default_scale.setDecimals(3);self.default_scale.setValue(self.settings.default_scale_um)
        self.default_scale.valueChanged.connect(self.default_changed);defaults.addWidget(self.default_scale)
        self.apply_all_nominal=self.button(defaults,'Применить всем снимкам',self.apply_nominal_all)
        self.apply_selected_nominal=self.button(defaults,'Применить выделенным',self.apply_nominal_selected)
        defaults.addStretch()
        confirmation=QHBoxLayout();layout.addLayout(confirmation)
        self.nominal_consent=QCheckBox('Номиналы линеек в таблице проверены')
        self.nominal_consent.setToolTip('Это согласие с надписью, например 50 мкм. Концы каждой линейки проверяет алгоритм; ручное подтверждение границ не устанавливается.')
        confirmation.addWidget(self.nominal_consent,1)
        self.confirm_button=self.button(confirmation,'Подтвердить выделенные результаты',self.confirm_selected)
        self.confirm_button.setToolTip('Явное ручное подтверждение границ и масштаба выделенных строк от имени пользователя. Предупреждения сохраняются.')

        self.full_structure=QCheckBox('Анализировать всю видимую структуру; исключать только надписи')
        self.full_structure.setChecked(self.settings.boolean('analysis/full_structure',True));layout.addWidget(self.full_structure)
        help_text=QLabel('Галочки выбирают снимки для сравнения. Ctrl/Shift выделяют строки для изменения масштаба и проверки.')
        help_text.setWordWrap(True);layout.addWidget(help_text)
        self.splitter=QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False);self.splitter.setHandleWidth(8)
        layout.addWidget(self.splitter,1)
        upper=QWidget();upper_layout=QVBoxLayout(upper);upper_layout.setContentsMargins(0,0,0,0)
        self.table=QTableWidget(0,11)
        self.table.setHorizontalHeaderLabels(['Файл / в сравнение','Тёмная область','Номинал, мкм','Масштаб, мкм/px','N','Среднее, мкм','SD, мкм','Медиана, мкм','Min, мкм','Max, мкм','Статус'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setWordWrap(False);self.table.setMinimumHeight(115)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setMinimumSectionSize(55)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        self.table.cellDoubleClicked.connect(lambda row,col:self.open_selected() if col!=2 else None)
        self.table.itemSelectionChanged.connect(self.update_details)
        self.table.itemChanged.connect(self.comparison_changed)
        upper_layout.addWidget(self.table,1)
        self.details=QTextEdit();self.details.setReadOnly(True);self.details.setMinimumHeight(65);self.details.setMaximumHeight(115)
        self.details.setPlaceholderText('Выделите строку: здесь показаны полный статус, калибровка и результаты каждого критерия.')
        upper_layout.addWidget(self.details)
        self.splitter.addWidget(upper)

        self.graph_tabs=QTabWidget()
        self.splitter.addWidget(self.graph_tabs)
        comparison_page=QWidget();comparison_layout=QVBoxLayout(comparison_page)
        compare_controls=QHBoxLayout()
        self.show_minmax=QCheckBox('Показывать min/max')
        self.show_minmax.setChecked(self.settings.boolean('plots/show_minmax',True))
        self.show_minmax.toggled.connect(self.request_plot_update);compare_controls.addWidget(self.show_minmax)
        self.button(compare_controls,'Все файлы',self.compare_all)
        self.button(compare_controls,'Только выделенные строки',self.compare_selected)
        compare_controls.addStretch();comparison_layout.addLayout(compare_controls)
        self.comparison_panel=PlotPanel(self.settings)
        comparison_layout.addWidget(self.comparison_panel,1)
        self.plot_layout=self.comparison_panel.layout()  # Совместимость прежнего рабочего окна.
        self.graph_tabs.addTab(comparison_page,'Сравнение толщины')

        distribution_page=QWidget();distribution_layout=QVBoxLayout(distribution_page)
        histogram_controls=QHBoxLayout()
        self.histogram_mode=QComboBox()
        self.histogram_mode.addItems(['Один снимок','Выбранные для сравнения'])
        histogram_controls.addWidget(self.histogram_mode)
        self.histogram_file=QComboBox();self.histogram_file.setMinimumContentsLength(15)
        histogram_controls.addWidget(self.histogram_file,1)
        histogram_controls.addWidget(QLabel('Интервалы:'))
        self.bins=QSpinBox();self.bins.setRange(3,200)
        self.bins.setValue(int(self.settings.number('plots/bins',20,3,200)));histogram_controls.addWidget(self.bins)
        self.density=QComboBox();self.density.addItems(['Плотность вероятности','Частоты'])
        self.density.setCurrentIndex(0 if self.settings.boolean('plots/density',True) else 1)
        histogram_controls.addWidget(self.density)
        distribution_layout.addLayout(histogram_controls)
        fit_controls=QHBoxLayout()
        fit_controls.addWidget(QLabel('Аппроксимации:'))
        self.fit_boxes: dict[str,QCheckBox]={}
        for name,label in [('normal','Нормальное'),('lognormal','Логнормальное'),('emg','EMG')]:
            box=QCheckBox(label);box.setChecked(self.settings.boolean('plots/fit_'+name,name=='normal'))
            box.toggled.connect(self.request_plot_update);fit_controls.addWidget(box);self.fit_boxes[name]=box
        fit_controls.addStretch();distribution_layout.addLayout(fit_controls)
        self.distribution_panel=PlotPanel(self.settings);distribution_layout.addWidget(self.distribution_panel,1)
        self.graph_tabs.addTab(distribution_page,'Распределения толщины')

        self.parameter_table=QTableWidget(0,5)
        self.parameter_table.setHorizontalHeaderLabels(['Снимок','Распределение','Параметр','Значение','Единицы'])
        self.parameter_table.setAlternatingRowColors(True);self.parameter_table.setWordWrap(False)
        self.parameter_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.parameter_table.horizontalHeader().setStretchLastSection(True)
        self.graph_tabs.addTab(self.parameter_table,'Параметры распределений')
        self.graph_tabs.setMinimumHeight(440)
        self.splitter.setSizes([290,560])
        self.splitter.setStretchFactor(0,1);self.splitter.setStretchFactor(1,2)
        self.info=QLabel('Нет выбранных файлов.');layout.addWidget(self.info)

        for signal in (self.bins.valueChanged,self.density.currentIndexChanged,
                       self.histogram_mode.currentIndexChanged,self.histogram_file.currentIndexChanged):
            signal.connect(self.request_plot_update)
        self.graph_tabs.currentChanged.connect(self.update_active_plot)
        geometry=self.settings.value('batch/geometry')
        if isinstance(geometry,QByteArray):self.restoreGeometry(geometry)
        saved_size=self.settings.value('batch/size')
        # restoreGeometry может уменьшить окно до виртуального экрана Qt.
        # Размер клиента сохраняем отдельно; позицию по-прежнему проверяет Qt.
        if isinstance(saved_size,QSize) and saved_size.isValid():self.resize(saved_size)
        splitter=self.settings.value('batch/splitter')
        if isinstance(splitter,QByteArray):self.splitter.restoreState(splitter)
        self.histogram_mode.setCurrentIndex(int(self.settings.number('plots/histogram_mode',0,0,1)))
        self.graph_tabs.setCurrentIndex(int(self.settings.number('plots/tab',0,0,2)))
        self.update_plot()

    def button(self,layout: QHBoxLayout,label: str,callback: Callable[...,object]) -> QPushButton:
        """Добавить обычную кнопку, подключённую к существующему действию."""
        button=QPushButton(label);layout.addWidget(button);button.clicked.connect(callback);return button

    def selected_paths(self) -> set[str]:
        """Получить пути выделенных строк независимо от сортировки таблицы."""
        return {str(self.table.item(index.row(),0).data(PATH_ROLE))
                for index in self.table.selectionModel().selectedRows()
                if self.table.item(index.row(),0) is not None}

    def current_item(self) -> BatchItem|None:
        """Разрешить текущую строку по идентификатору, а не по номеру в списке."""
        cell=self.table.item(self.table.currentRow(),0)
        path=cell.data(PATH_ROLE) if cell else None
        return next((item for item in self.items if item.path==path),None)

    def plotted_items(self) -> list[BatchItem]:
        """Вернуть отмеченные файлы в видимом (отсортированном) порядке."""
        by_path={item.path:item for item in self.items}
        result=[]
        for row in range(self.table.rowCount()):
            cell=self.table.item(row,0)
            if cell and cell.checkState()==Qt.CheckState.Checked:
                item=by_path.get(cell.data(PATH_ROLE))
                if item is not None:result.append(item)
        return result

    def add_paths(self,paths: Sequence[str|Path]) -> None:
        """Добавить TIFF, предлагая 50 мкм только новым, ещё не сохранённым полям."""
        existing={item.path.casefold() for item in self.items}
        for path in collect_images(paths):
            if path.casefold() not in existing:
                self.items.append(BatchItem(path));existing.add(path.casefold())
                self.nominals[path]=self.default_scale.value()
        self.refresh_table();self.update_plot()

    def add_files(self) -> None:
        """Выбрать файлы с восстановлением последней папки."""
        paths,_=QFileDialog.getOpenFileNames(self,'Выберите SEM-снимки',self.settings.last_folder,'TIFF (*.tif *.tiff)')
        if paths:self.settings.set_value('files/last_folder',str(Path(paths[0]).parent))
        self.add_paths(paths)

    def add_folder(self) -> None:
        """Добавить TIFF верхнего уровня выбранной папки."""
        folder=QFileDialog.getExistingDirectory(self,'Папка с TIFF',self.settings.last_folder)
        if folder:
            self.settings.set_value('files/last_folder',folder)
            self.add_paths(collect_images(folder=folder))

    def choose_output(self) -> None:
        """Выбрать папку нового экспорта, не пересчитывая прежние результаты."""
        folder=QFileDialog.getExistingDirectory(self,'Папка результатов',self.settings.last_folder)
        if folder:
            self.output.setText(folder);self.settings.set_value('files/last_folder',folder)

    def default_changed(self,value: float) -> None:
        """Сохранить предложение для следующих файлов; существующие не менять."""
        self.settings.set_value('calibration/default_um',value)
        self.nominal_consent.setChecked(False)

    def apply_nominal_all(self) -> None:
        """Применить подпись линейки ко всем строкам по явному действию."""
        self.apply_bulk_nominal(None)

    def apply_nominal_selected(self) -> None:
        """Изменить только выделенные Ctrl/Shift строки, независимо от сортировки."""
        paths=self.selected_paths()
        if not paths:self.info.setText('Выделите строки таблицы для изменения номинала.');return
        self.apply_bulk_nominal(paths)

    def apply_bulk_nominal(self,paths: set[str]|None) -> None:
        """Изменить номиналы, обновить редактор и явно снять старые подтверждения."""
        value=self.default_scale.value();apply_nominal_length(self.items,value,paths)
        targets=[item for item in self.items if paths is None or item.path in paths]
        for item in targets:self.nominals[item.path]=value
        self.nominal_consent.setChecked(False);self.refresh_table();self.update_plot()
        parent=self.parent()
        if parent and getattr(parent,'project',None):parent.sync_controls();parent.update_results()
        self.info.setText(f'Подпись {value:g} мкм применена к {len(targets)} снимкам. Изменённые масштабы требуют подтверждения.')

    def refresh_table(self) -> None:
        """Обновить строки, сохранив сортировку, выделение и ручную калибровку."""
        selected=self.selected_paths();current=self.current_item()
        current_path=current.path if current else None
        header=self.table.horizontalHeader();sort_column=header.sortIndicatorSection();sort_order=header.sortIndicatorOrder()
        scroll=self.table.verticalScrollBar().value()
        self._refreshing=True;self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.items))
        for row,item in enumerate(self.items):
            record=comparison_record(item);p=item.project
            k=record['scale_um_per_px'];candidate=record['scale_candidate_um_per_px']
            scale=f'{k:.7g} '+('✓' if record['scale_confirmed'] else '(авто, предвар.)') if k is not None else (
                f'{candidate:.7g} (кандидат)' if candidate is not None else 'Неизвестен')
            data=[record['file'],SIDE_LABELS.get(record['orientation'],'Не определено'),'',
                  scale,str(record['N']),
                  *[f'{record[key]:.5g}' if record[key] is not None else '—'
                    for key in ('mean_um','std_um','median_um','min_um','max_um')],
                  record['review_state'] if p else (item.error or 'Не обработан')]
            numeric={3:k,4:record['N'],5:record['mean_um'],6:record['std_um'],
                     7:record['median_um'],8:record['min_um'],9:record['max_um']}
            for col,value in enumerate(data):
                if col==2:continue
                cell=NumericItem(value) if col in numeric else QTableWidgetItem(value)
                cell.setFlags(cell.flags()&~Qt.ItemFlag.ItemIsEditable)
                if col in numeric:cell.setData(SORT_ROLE,numeric[col])
                if col==0:
                    cell.setData(PATH_ROLE,item.path);cell.setToolTip(item.path)
                    cell.setFlags(cell.flags()|Qt.ItemFlag.ItemIsUserCheckable)
                    cell.setCheckState(Qt.CheckState.Checked if self.compare_paths is None or item.path in self.compare_paths else Qt.CheckState.Unchecked)
                if col==10:
                    state=record['review_state']
                    color='#d9f0e2' if state==USER_CONFIRMED else ('#dcebf9' if state==AUTO_PASSED else '#fff0ce')
                    if item.error or (p and p.quality_report and p.quality_report.has_errors):color='#f7d8d8'
                    cell.setBackground(QColor(color));cell.setToolTip(record['status'])
                self.table.setItem(row,col,cell)
            spinner=QDoubleSpinBox();spinner.setRange(0,1e6);spinner.setDecimals(3)
            spinner.setSpecialValueText('Не задан')
            nominal=p.calibration.length_um if p and p.calibration else (
                p.scale_length_hint if p and p.scale_length_hint is not None else self.nominals.get(item.path,self.default_scale.value()))
            spinner.setValue(nominal or 0)
            spinner.valueChanged.connect(lambda value,path=item.path:self.nominal_changed(path,value))
            self.table.setCellWidget(row,2,spinner)
        widths=[180,105,125,185,65,115,100,125,95,95,300]
        if not self._columns_initialized:
            for col,width in enumerate(widths):self.table.setColumnWidth(col,width)
            self._columns_initialized=True
        self.table.setSortingEnabled(True)
        if sort_column>=0:self.table.sortItems(sort_column,sort_order)
        selection=self.table.selectionModel()
        selection.clearSelection()
        from PySide6.QtCore import QItemSelectionModel
        for row in range(self.table.rowCount()):
            path=self.table.item(row,0).data(PATH_ROLE)
            if path in selected:
                selection.select(self.table.model().index(row,0),QItemSelectionModel.SelectionFlag.Select|QItemSelectionModel.SelectionFlag.Rows)
            if path==current_path:
                selection.setCurrentIndex(self.table.model().index(row,0),QItemSelectionModel.SelectionFlag.NoUpdate)
        self.table.verticalScrollBar().setValue(scroll)
        self._refreshing=False
        self.refresh_file_selectors();self.update_details();self.update_counts()

    def refresh_file_selectors(self) -> None:
        """Сохранить выбор индивидуального поля при пересортировке/обработке."""
        for combo in (self.histogram_file,):
            path=combo.currentData();combo.blockSignals(True);combo.clear()
            for item in self.items:combo.addItem(Path(item.path).name,item.path)
            index=combo.findData(path)
            if index>=0:combo.setCurrentIndex(index)
            combo.blockSignals(False)

    def update_counts(self) -> None:
        """Показать число готовых полей и полей с существенными предупреждениями."""
        processed=sum(bool(item.project and item.project.rows) for item in self.items)
        warnings=sum(bool(item.error or (item.project and item.project.quality_report and not item.project.quality_report.passed))
                     for item in self.items)
        self.info.setText(f'Снимков: {len(self.items)} · обработано: {processed} · с предупреждениями: {warnings}. '
                         'N локальных отсчётов не является числом независимых образцов.')

    def update_details(self) -> None:
        """Показать полный статус выбранной строки и все критерии автопроверки."""
        if self._refreshing:return
        item=self.current_item()
        if item is None:self.details.clear();return
        lines=[item.path]
        if item.error:lines.append('Ошибка: '+item.error)
        p=item.project
        if p:
            lines.extend([p.status,*p.warnings])
            if p.calibration:
                cal=p.calibration
                lines.append(f'Линейка: {cal.length_um} мкм / {cal.length_px:.4g} px. '
                             f'Номинал подтверждён: {cal.nominal_confirmed or cal.confirmed}; полная ручная проверка: {cal.confirmed}.')
            if p.quality_report:
                lines.extend(('✓ ' if check.passed else '⚠ ')+check.label+': '+check.detail
                             for check in p.quality_report.checks)
        self.details.setPlainText('\n'.join(lines))

    def nominal_changed(self,path: str,value: float) -> None:
        """Явное изменение длины снимает прежнее согласие с этим номиналом."""
        self.nominals[path]=value or None
        item=next(i for i in self.items if i.path==path);p=item.project
        if p:
            p.scale_length_hint=value or None
            if p.calibration:
                p.calibration.set_nominal(value or None)
            if p.rows:p.check_quality()
            parent=self.parent()
            if parent and getattr(parent,'project',None) is p:
                parent.sync_controls();parent.update_results()
        self.nominal_consent.setChecked(False);self.refresh_table();self.update_plot()

    def start(self) -> None:
        """Обработать новые поля и проверить сохранённые, не затирая их значения."""
        if not self.items or (self.worker and self.worker.isRunning()):return
        paths=[item.path for item in self.items]
        lengths={path:self.nominals.get(path,self.default_scale.value()) for path in paths}
        previous={item.path:item.project for item in self.items if item.project is not None}
        for path,p in previous.items():
            lengths[path]=p.calibration.length_um if p.calibration else p.scale_length_hint
        consent=set(paths) if self.nominal_consent.isChecked() else set()
        self.worker=BatchWorker(paths,self.output.text(),lengths,self,confirmed_nominals=consent,
                                existing_projects=previous,validation_config=self.settings.validation,
                                segmentation_backend=self.segmentation_mode.currentData(),
                                model_path=self.model_file.text().strip() or None,neural_device=self.neural_device.currentData(),
                                full_structure=self.full_structure.isChecked())
        self.worker.progress.connect(self.progress);self.worker.succeeded.connect(self.batch_completed)
        self.worker.failed.connect(lambda error:QMessageBox.warning(self,'Ошибка пакетного анализа',error))
        self.worker.finished.connect(lambda:self.set_busy(False))
        self.set_busy(True);self.worker.start()

    def set_busy(self,busy: bool) -> None:
        """Не разрешать редактировать проекты одновременно с их сохранением."""
        for widget in (self.add_files_button,self.folder_button,self.restore_button,self.run_button,
                       self.inspect_button,self.export_button,self.output_button,self.output,self.table,
                       self.default_scale,self.nominal_consent,self.confirm_button,self.validation_button):
            widget.setEnabled(not busy)
        for widget in (self.segmentation_mode,self.model_file,self.model_button,self.neural_device):widget.setEnabled(not busy)
        for widget in (self.apply_all_nominal,self.apply_selected_nominal):widget.setEnabled(not busy)
        self.full_structure.setEnabled(not busy)

    def choose_model(self) -> None:
        """Выбрать локальную сеть для следующего явно запущенного пакета."""
        path,_=QFileDialog.getOpenFileName(self,'Модель WC U-Net',str(Path(__file__).parent/'models'),'WC model (*.wcmodel.npz)')
        if path:
            self.model_file.setText(path);self.settings.set_value('neural/model_path',path)
            self.segmentation_mode.setCurrentIndex(self.segmentation_mode.findData('neural'))

    def algorithm_changed(self) -> None:
        """Для нового нейросетевого расчёта предложить отдельную папку результатов."""
        if self.segmentation_mode.currentData()=='neural' and Path(self.output.text())==Path(__file__).parent/'results/batch':
            self.output.setText(str(Path(__file__).parent/'results/neural_batch'))

    def progress(self,index: int,total: int,item: BatchItem) -> None:
        """Обновлять один готовый проект, оставляя графики на основной нити Qt."""
        self.items[index]=item;self.refresh_table()
        self.info.setText(f'Обработано и проверено {index+1}/{total}. Подготавливается экспорт…')

    def batch_completed(self,items: list[BatchItem]) -> None:
        """Показать завершённый пакет и отдельный график активной вкладки."""
        self.items=items;self.refresh_table();self.update_plot()

    def open_selected(self) -> None:
        """Открыть проект текущей строки в основном существующем редакторе."""
        if self.worker and self.worker.isRunning():return
        item=self.current_item()
        if item is None:return
        if item.project is None:
            QMessageBox.warning(self,'Снимок не открыт',item.error or 'Сначала выполните анализ.');return
        self.projectActivated.emit(item.project);self.hide()

    def update_project(self,project: Project) -> None:
        """Отразить правки редактора в соответствующей строке по полному пути."""
        for item in self.items:
            if Path(item.path)==Path(project.image_path):
                item.project=project
                if project.rows:item.error=''
                self.refresh_table()
                if self.isVisible():self.request_plot_update()
                break

    def comparison_changed(self,item: QTableWidgetItem) -> None:
        """Галочки управляют выбором графика, не подтверждением результатов."""
        if self._refreshing or item.column()!=0:return
        self.compare_paths={i.path for i in self.plotted_items()}
        self.request_plot_update()

    def compare_all(self) -> None:
        """Вернуть все поля в сравнение."""
        self.compare_paths=None;self.refresh_table();self.update_plot()

    def compare_selected(self) -> None:
        """Сравнивать ровно выделенные пользователем строки."""
        self.compare_paths=self.selected_paths();self.refresh_table();self.update_plot()

    def confirm_selected(self) -> None:
        """Подтвердить выделенные строки только после нажатия специальной кнопки."""
        paths=self.selected_paths()
        count,messages=confirm_selected_results(self.items,paths,user_action=True)
        self.refresh_table();self.update_plot()
        parent=self.parent()
        if parent and getattr(parent,'project',None):parent.sync_controls();parent.update_results()
        self.info.setText(f'Подтверждено пользователем: {count}. '+('; '.join(messages) if messages else
                         'Предупреждения сохранены в панели подробностей.'))
        if not paths:self.info.setText('Сначала выделите строки для ручного подтверждения (Ctrl/Shift).')

    def request_plot_update(self,*args: object) -> None:
        """Объединить частые переключения контролов в одну отрисовку Qt."""
        if self._refreshing or self._plot_pending or self._closing:return
        self._plot_pending=True;QTimer.singleShot(80,self.update_plot)

    def selected_models(self) -> tuple[str,...]:
        """Вернуть выбранные семейства распределений без подмены эмпирики."""
        return tuple(name for name,box in self.fit_boxes.items() if box.isChecked())

    def project_by_path(self,path: str|None) -> BatchItem|None:
        """Найти индивидуальное поле для профиля/гистограммы."""
        return next((item for item in self.items if item.path==path),None)

    def individual_figure(self,path: str|None,histogram: bool) -> Figure:
        """Показать отдельную гистограмму, в px при неизвестном k."""
        item=self.project_by_path(path)
        if item is None or item.project is None or not item.project.rows:
            return histogram_figure([],status='Выберите обработанный снимок.')
        p=item.project;p.check_quality();k=p.display_k
        status=Path(item.path).name+' · '+p.status
        models=self.selected_models()
        fits=fit_distributions(p.values(preview=True),p.independent,models=models) if models else []
        return histogram_figure(p.values(preview=True),k,fits,status,bins=self.bins.value(),density=self.density.currentIndex()==0)

    def update_parameter_table(self) -> None:
        """Параметры всех отмеченных снимков с именами и единицами каждого поля."""
        rows=[]
        for item in self.plotted_items():
            p=item.project
            if p is None or not p.rows or item.error:continue
            p.check_quality();unit='мкм' if p.display_k else 'px'
            key=(p.quality_report.fingerprint,p.independent,self.selected_models(),unit)
            if key not in self._parameter_cache:
                self._parameter_cache[key]=fit_distributions(p.values(preview=True),p.independent,models=self.selected_models())
            for fit in self._parameter_cache[key]:
                parameters=distribution_parameters(fit,unit)
                if not parameters:rows.append((Path(item.path).name,MODEL_LABELS[fit['name']],'—','Не определены','',"; ".join(fit['warnings'])))
                for parameter in parameters:
                    rows.append((Path(item.path).name,MODEL_LABELS[fit['name']],parameter['symbol'],
                                 f"{parameter['value']:.6g}",parameter['unit'],parameter['description']))
        self.parameter_table.setRowCount(len(rows))
        for row,values in enumerate(rows):
            for column,value in enumerate(values[:5]):
                cell=QTableWidgetItem(value);cell.setToolTip(values[5]);cell.setFlags(cell.flags()&~Qt.ItemFlag.ItemIsEditable)
                self.parameter_table.setItem(row,column,cell)

    def update_active_plot(self,*args: object) -> None:
        """Ленивая отрисовка: 50 полей не создают 50 одновременно открытых холстов."""
        if self._closing:return
        tab=self.graph_tabs.currentIndex()
        protected={Path(item.path).resolve() for item in self.items}
        for panel in (self.comparison_panel,self.distribution_panel):panel.protected_paths=protected
        if tab==0:
            self.comparison_panel.set_builder(lambda:comparison_thickness_figure(self.plotted_items(),
                                                        show_minmax=self.show_minmax.isChecked()))
        elif tab==1:
            if self.histogram_mode.currentIndex()==0:
                self.distribution_panel.set_builder(lambda:self.individual_figure(self.histogram_file.currentData(),True))
            else:
                self.distribution_panel.set_builder(lambda:distributions_figure(self.plotted_items(),bins=self.bins.value(),
                    density=self.density.currentIndex()==0,models=self.selected_models()))
        else:
            self.update_parameter_table()

    def update_plot(self) -> None:
        """Обновить активную вкладку; масштабирование уже созданного Figure ведёт Qt."""
        self._plot_pending=False
        if not self._closing:self.update_active_plot()

    def export(self) -> None:
        """Обновить общий и индивидуальный экспорт в выбранной новой папке."""
        try:
            export_batch(self.items,self.output.text());self.refresh_table();self.update_plot()
            self.info.setText('Индивидуальные результаты и общий экспорт обновлены; отдельные PNG — 300 DPI.')
        except Exception as exc:QMessageBox.warning(self,'Ошибка экспорта',str(exc))

    def restore(self) -> None:
        """Загрузить пакет с его номиналами и подтверждениями, сохраняя новый default."""
        path,_=QFileDialog.getOpenFileName(self,'Открыть пакет',self.settings.last_folder,'batch.json (*.json)')
        if path:
            try:
                self.items=restore_batch(path);self.output.setText(str(Path(path).parent))
                self.settings.set_value('files/last_folder',str(Path(path).parent))
                self.table.setRowCount(0);self.refresh_table();self.update_plot()
            except Exception as exc:QMessageBox.warning(self,'Ошибка чтения пакета',str(exc))

    def validation_options(self) -> None:
        """Настроить сохраняемые физически интерпретируемые пороги автоконтроля."""
        dialog=QDialog(self);dialog.setWindowTitle('Параметры автоматической проверки')
        form=QFormLayout(dialog);config=self.settings.validation;editors={}
        labels={'minimum_measurements':'Минимум измерений','maximum_contour_slope':'Максимальный наклон контура',
                'relative_jump_limit':'Относительный порог скачка d','jump_fraction_limit':'Допустимая доля скачков',
                'endpoint_fraction_limit':'Допустимая доля краевых минимумов',
                'rotation_tolerance_px':'Допуск поворотов, px','rotation_sample_limit':'Число отсчётов поворотного теста'}
        for name,label in labels.items():
            value=getattr(config,name)
            if isinstance(value,int):
                editor=QSpinBox();editor.setRange(2 if name=='minimum_measurements' else 8,10000)
            else:
                editor=QDoubleSpinBox();editor.setDecimals(9 if name=='rotation_tolerance_px' else 3)
                editor.setRange(0 if name.endswith('fraction_limit') else 1e-9,1 if name.endswith('fraction_limit') else 10000)
            editor.setValue(value);form.addRow(label,editor);editors[name]=editor
        rotation=QCheckBox('Включить поворотный контроль (для полного автоуспеха)')
        rotation.setChecked(config.check_rotation);form.addRow(rotation)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);form.addRow(buttons)
        if dialog.exec()==QDialog.DialogCode.Accepted:
            values={name:editor.value() for name,editor in editors.items()};values['check_rotation']=rotation.isChecked()
            new=ValidationConfig(**values);self.settings.save_validation(new)
            for item in self.items:
                if item.project and item.project.rows:item.project.check_quality(new)
            self.refresh_table();self.update_plot()

    def save_settings(self) -> None:
        """Сохранить геометрию, разделитель и настройки рисунков, а не коэффициенты k."""
        self.settings.set_value('batch/geometry',self.saveGeometry())
        self.settings.set_value('batch/size',self.size())
        self.settings.set_value('batch/splitter',self.splitter.saveState())
        self.settings.set_value('batch/header',self.table.horizontalHeader().saveState())
        self.settings.set_value('batch/columns_initialized',True)
        self.settings.set_value('plots/bins',self.bins.value())
        self.settings.set_value('plots/density',self.density.currentIndex()==0)
        self.settings.set_value('plots/show_minmax',self.show_minmax.isChecked())
        self.settings.set_value('plots/histogram_mode',self.histogram_mode.currentIndex())
        self.settings.set_value('plots/tab',self.graph_tabs.currentIndex())
        self.settings.set_value('analysis/full_structure',self.full_structure.isChecked())
        for name,box in self.fit_boxes.items():self.settings.set_value('plots/fit_'+name,box.isChecked())
        self.settings.sync()

    def closeEvent(self,event: QCloseEvent) -> None:
        """Сохранить настройки; активный расчёт нельзя оборвать закрытием окна."""
        if self.worker and self.worker.isRunning():
            self.info.setText('Дождитесь завершения пакетного анализа.');event.ignore();return
        self.save_settings();self._closing=True
        super().closeEvent(event)

    def showEvent(self,event: QShowEvent) -> None:
        """Повторное открытие того же окна возвращает отрисовку вкладок."""
        self._closing=False
        header=self.settings.value('batch/header')
        if isinstance(header,QByteArray):self.table.horizontalHeader().restoreState(header)
        super().showEvent(event)
