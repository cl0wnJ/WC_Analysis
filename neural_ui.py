"""Окно обучающей выборки и U-Net, встроенное в существующий SEM-редактор."""
from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread,Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (QCheckBox,QComboBox,QDialog,QDoubleSpinBox,QFileDialog,
    QFormLayout,QHBoxLayout,QLabel,QLineEdit,QMessageBox,QPushButton,QSpinBox,QTextEdit,QVBoxLayout,QWidget)

from app_settings import ApplicationSettings
from neural_data import import_red_annotation,read_manifest,save_sample
from workflow import Project
from ui_widgets import (SafeComboBox as QComboBox,SafeSpinBox as QSpinBox,
                        SafeDoubleSpinBox as QDoubleSpinBox,apply_theme)


class NeuralWorker(QThread):
    """Импорт/обучение в фоне; Qt-виджеты из рабочего потока не изменяются."""
    progress=Signal(object)
    succeeded=Signal(object)
    failed=Signal(str)

    def __init__(self,job: Callable[[NeuralWorker],Any],parent: QWidget) -> None:
        """Принять действие с доступом к отмене и сигналу прогресса."""
        super().__init__(parent);self.job=job

    def run(self) -> None:
        """Передать результат или понятную ошибку в основной поток."""
        try:self.succeeded.emit(self.job(self))
        except Exception as exc:self.failed.emit(f'{type(exc).__name__}: {exc}')


class NeuralTrainingDialog(QDialog):
    """Управление подтверждёнными разметками и локальным обучением на CPU/CUDA."""
    projectImported=Signal(object)
    modelSelected=Signal(str)

    def __init__(self,settings: ApplicationSettings,project: Project|None=None,parent: QWidget|None=None) -> None:
        """Создать инструменты без импорта тяжёлого PyTorch до запуска обучения."""
        super().__init__(parent);self.settings=settings;self.project=project;self.worker: NeuralWorker|None=None
        apply_theme(self)
        self.setWindowTitle('WC — разметки и обучение нейросети');self.resize(850,730)
        layout=QVBoxLayout(self)
        note=QLabel('Сеть обучается на чистых серых изображениях. Красная копия задаёт только маску. '
                    'Одна группа позволяет эксперимент, но не проверку на новых снимках.')
        note.setWordWrap(True);layout.addWidget(note)
        form=QFormLayout();layout.addLayout(form)
        default_data=Path(__file__).parent/'training_data'/'WC_references_v2'
        if not (default_data/'manifest.json').exists():default_data=default_data.with_name('D4_reference')
        if not (default_data/'manifest.json').exists():default_data=default_data.parent
        self.dataset=QLineEdit(str(settings.value('neural/dataset',default_data)))
        row=QHBoxLayout();row.addWidget(self.dataset);self.folder_button=QPushButton('Выбрать папку');row.addWidget(self.folder_button)
        self.folder_button.clicked.connect(self.choose_dataset);form.addRow('Обучающая выборка:',row)
        self.group=QLineEdit();self.group.setPlaceholderText('Один образец/дубликаты — один ID; пусто = ID пикселей')
        form.addRow('Группа независимости:',self.group)
        self.nominal=QDoubleSpinBox();self.nominal.setRange(0,1e6);self.nominal.setDecimals(3)
        self.nominal.setSpecialValueText('Неизвестен');form.addRow('Номинал при импорте, мкм:',self.nominal)
        self.annotation_checked=QCheckBox('Красная граница на импортируемой копии проверена мной')
        layout.addWidget(self.annotation_checked)
        buttons=QHBoxLayout();layout.addLayout(buttons)
        self.import_button=QPushButton('Импорт: оригинал + красная разметка');buttons.addWidget(self.import_button)
        self.current_button=QPushButton('Добавить текущий проверенный проект');buttons.addWidget(self.current_button)
        self.import_button.clicked.connect(self.import_pair);self.current_button.clicked.connect(self.add_current)
        self.count_label=QLabel();self.count_label.setWordWrap(True);layout.addWidget(self.count_label)
        self.use_validation=QCheckBox('Выделять отдельные группы для независимой проверки')
        self.use_validation.setChecked(True)
        self.use_validation.setToolTip('Если выключено, сеть обучается на всех разметках, а независимая точность не оценивается.')
        layout.addWidget(self.use_validation)
        params=QFormLayout();layout.addLayout(params)
        self.epochs=QSpinBox();self.epochs.setRange(1,1000);self.epochs.setValue(30);params.addRow('Эпохи:',self.epochs)
        self.steps=QSpinBox();self.steps.setRange(1,1000);self.steps.setValue(24);params.addRow('Шагов за эпоху:',self.steps)
        self.patch=QComboBox();self.patch.addItems(['128','256','384','512']);self.patch.setCurrentText('256')
        params.addRow('Патч, px:',self.patch)
        self.batch=QSpinBox();self.batch.setRange(1,8);self.batch.setValue(2);params.addRow('Батч:',self.batch)
        self.device=QComboBox()
        for label,key in [('Автоматически','auto'),('NVIDIA CUDA','cuda'),('CPU','cpu')]:self.device.addItem(label,key)
        params.addRow('Вычисления:',self.device)
        self.output=QLineEdit(str(Path(__file__).parent/'models'/'wc_unet.wcmodel.npz'))
        params.addRow('Файл модели:',self.output)
        self.initial_model=QLineEdit();self.initial_model.setPlaceholderText('Пусто — обучить с нуля')
        initial_row=QHBoxLayout();initial_row.addWidget(self.initial_model)
        self.initial_button=QPushButton('Выбрать');self.initial_button.clicked.connect(self.choose_initial_model);initial_row.addWidget(self.initial_button)
        params.addRow('Продолжить обучение модели:',initial_row)
        train_buttons=QHBoxLayout();layout.addLayout(train_buttons)
        self.train_button=QPushButton('Обучить');self.cancel_button=QPushButton('Остановить');self.cancel_button.setEnabled(False)
        self.load_button=QPushButton('Выбрать готовую модель для анализа')
        for button in (self.train_button,self.cancel_button,self.load_button):train_buttons.addWidget(button)
        self.train_button.clicked.connect(self.train);self.cancel_button.clicked.connect(self.cancel);self.load_button.clicked.connect(self.select_model)
        self.log=QTextEdit();self.log.setReadOnly(True);layout.addWidget(self.log,1)
        self.dataset.editingFinished.connect(self.refresh_count);self.refresh_count()

    def refresh_count(self) -> None:
        """Показать число исходников и реальных групп, а не число кропов."""
        try:
            records=read_manifest(self.dataset.text());groups={r.get('group_id') or r['source_id'] for r in records}
            self.count_label.setText(f'Исходников: {len(records)}; групп: {len(groups)}. '+
                ('Независимой проверки пока нет.' if len(groups)<2 else 'Train/val разделяются только целыми группами.'))
        except (ValueError,OSError,KeyError) as exc:self.count_label.setText(str(exc))

    def choose_dataset(self) -> None:
        """Выбрать локальную папку; снимки в облако не отправляются."""
        path=QFileDialog.getExistingDirectory(self,'Выборка разметок',self.settings.last_folder)
        if path:self.dataset.setText(path);self.refresh_count()

    def run_job(self,job: Callable[[NeuralWorker],Any]) -> None:
        """Запустить единственное фоновое действие и защитить параметры от правки."""
        if self.worker and self.worker.isRunning():return
        self.worker=NeuralWorker(job,self);self.worker.progress.connect(self.progress)
        self.worker.succeeded.connect(self.done_job);self.worker.failed.connect(self.log.append)
        self.worker.finished.connect(lambda:self.set_busy(False));self.set_busy(True);self.worker.start()

    def set_busy(self,busy: bool) -> None:
        """Не допускать гонки импорта и записи обучающих файлов."""
        for control in (self.dataset,self.group,self.folder_button,self.import_button,self.current_button,
                        self.train_button,self.load_button,self.epochs,self.steps,self.patch,self.batch,
                        self.device,self.output,self.nominal,self.annotation_checked,self.use_validation,
                        self.initial_model,self.initial_button):control.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)

    def import_pair(self) -> None:
        """Импортировать разметку только после явного согласия с красной линией."""
        if not self.annotation_checked.isChecked():
            QMessageBox.information(self,'Проверка разметки','Сначала подтвердите, что красная граница на копии правильная.');return
        raw,_=QFileDialog.getOpenFileName(self,'Чистый исходный SEM',self.settings.last_folder,'Изображения (*.tif *.tiff *.png)')
        if not raw:return
        marked,_=QFileDialog.getOpenFileName(self,'Копия с красной границей',str(Path(raw).parent),'Изображения (*.tif *.tiff *.png)')
        if not marked:return
        dataset=self.dataset.text();nominal=self.nominal.value() or None;group=self.group.text()
        self.run_job(lambda worker:import_red_annotation(raw,marked,dataset,length_um=nominal,group_id=group))

    def add_current(self) -> None:
        """Добавить существующий ручной контур; автограница не становится эталоном."""
        if self.project is None or not self.project.boundaries_reviewed:
            QMessageBox.information(self,'Нет проверенной разметки','Откройте кадр, исправьте G и подтвердите границы в основном окне.');return
        snapshot=copy.deepcopy(self.project);dataset=self.dataset.text();group=self.group.text()
        self.run_job(lambda worker:save_sample(snapshot,dataset,group_id=group))

    def train(self) -> None:
        """Запустить обучение без блокировки интерфейса и без автоаттестации модели."""
        from neural_model import train_model
        dataset=self.dataset.text();output=self.output.text()
        params={'epochs':self.epochs.value(),'steps_per_epoch':self.steps.value(),
                'patch':int(self.patch.currentText()),'batch_size':self.batch.value(),'device':self.device.currentData(),
                'validation_fraction':.2 if self.use_validation.isChecked() else 0.,
                'initial_model':self.initial_model.text().strip() or None}
        self.log.append('Обучение: независимая validation Dice показывается только при отдельной группе.')
        self.run_job(lambda worker:train_model(dataset,output,**params,callback=worker.progress.emit,cancelled=worker.isInterruptionRequested))

    def progress(self,entry: dict[str,Any]) -> None:
        """Раздельно показывать loss и независимую метрику валидации."""
        value=entry['validation_dice'];validation=f'{value:.4f}' if value is not None else 'нет независимой группы'
        self.log.append(f"Эпоха {entry['epoch']}: loss={entry['loss']:.5f}; validation Dice: {validation}")

    def done_job(self,result: Any) -> None:
        """Применить импортированный проект либо предложить созданную модель."""
        if isinstance(result,Project):
            self.project=result;self.projectImported.emit(result);self.log.append('Разметка импортирована в выборку и открыта в редакторе.')
        else:
            self.log.append(str(result))
            if str(result).endswith('.wcmodel.npz'):
                self.settings.set_value('neural/model_path',str(result));self.modelSelected.emit(str(result))
        self.settings.set_value('neural/dataset',self.dataset.text());self.refresh_count()

    def select_model(self) -> None:
        """Передать путь модели основному анализу, не выполняя расчёт самовольно."""
        path,_=QFileDialog.getOpenFileName(self,'Модель WC U-Net',str(Path(self.output.text()).parent),'WC model (*.wcmodel.npz)')
        if path:self.settings.set_value('neural/model_path',path);self.modelSelected.emit(path)

    def choose_initial_model(self) -> None:
        """Выбрать начальные веса для дообучения; сохранение идёт в новый файл."""
        path,_=QFileDialog.getOpenFileName(self,'Начальная модель для дообучения',str(Path(__file__).parent/'models'),'WC model (*.wcmodel.npz)')
        if path:self.initial_model.setText(path)

    def cancel(self) -> None:
        """Отмена проверяется между батчами; прежняя готовая модель сохраняется."""
        if self.worker:self.worker.requestInterruption();self.log.append('Запрошена остановка обучения…')

    def closeEvent(self,event: QCloseEvent) -> None:
        """Нельзя уничтожать активный QThread при закрытии диалога."""
        if self.worker and self.worker.isRunning():self.cancel();event.ignore();return
        self.settings.set_value('neural/dataset',self.dataset.text());super().closeEvent(event)
