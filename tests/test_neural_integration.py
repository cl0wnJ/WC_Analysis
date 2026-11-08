"""Новый режим живёт в прежнем окне, старые проверенные проекты защищены."""
import time
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from batch_analysis import analyze_batch
from gui import MainWindow
from workflow import Project
from test_quality_control import automatic_project
from test_neural_model import dataset


def test_training_dialog_selects_model_without_confirming_result(tmp_path):
    torch=pytest.importorskip('torch');torch.set_num_threads(2)
    app=QApplication.instance() or QApplication([]);p=automatic_project(tmp_path)
    data=dataset(tmp_path);window=MainWindow(autoload=False);window.activate_batch_project(p)
    window.show();window.open_neural_training();dialog=window.neural_dialog
    dialog.dataset.setText(str(data));dialog.output.setText(str(tmp_path/'gui.wcmodel.npz'))
    dialog.epochs.setValue(1);dialog.steps.setValue(1);dialog.patch.setCurrentText('128');dialog.batch.setValue(1)
    dialog.device.setCurrentIndex(dialog.device.findData('cpu'));dialog.train()
    deadline=time.monotonic()+30
    while dialog.worker.isRunning() and time.monotonic()<deadline:app.processEvents();time.sleep(.02)
    assert not dialog.worker.isRunning()
    for _ in range(4):app.processEvents();time.sleep(.03)
    assert (tmp_path/'gui.wcmodel.npz').exists()
    assert window.segmentation_mode.currentData()=='neural'
    assert 'нет независимой группы' in dialog.log.toPlainText()
    assert not p.boundaries_reviewed and not p.calibration.confirmed
    assert p.segmentation_backend=='texture'  # выбор модели сам не пересчитывает проект.
    dialog.close();window.close();app.processEvents()


def test_preserve_reviewed_results_when_batch_backend_changes(tmp_path):
    p=automatic_project(tmp_path);p.boundaries_reviewed=True;p.calibration.confirmed=True
    old=p.inner.copy();old_k=p.k
    items=analyze_batch([p.image_path],tmp_path/'new',existing_projects={p.image_path:p},
                        segmentation_backend='neural',model_path=str(tmp_path/'missing.wcmodel.npz'))
    assert 'Подтверждённый проект сохранён' in items[0].error
    assert items[0].project.segmentation_backend=='texture'
    assert items[0].project.boundaries_reviewed and items[0].project.k==old_k
    assert np.array_equal(p.inner,old)


def test_neural_project_restores_contours_without_available_weights(tmp_path):
    p=automatic_project(tmp_path);p.segmentation_backend='neural';p.model_path=str(tmp_path/'not_here.wcmodel.npz')
    p.diagnostics.update(segmentation_reliable=False,boundary_representation='polyline',model_training_image=True)
    p.check_quality();p.save(tmp_path/'neural.json')
    restored=Project.restore(tmp_path/'neural.json')
    assert restored.segmentation_backend=='neural' and restored.model_path==p.model_path
    assert np.array_equal(restored.inner,p.inner)
    assert not restored.quality_report.passed and not restored.boundaries_reviewed
