import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import time
import numpy as np
import tifffile
import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt,QPointF
from gui import MainWindow
from synthetic_validation import synthetic_image
from workflow import Project
from image_processing import Calibration


def test_gui_worker_clicks_calibration_and_manual_correction(tmp_path):
    app=QApplication.instance() or QApplication([])
    img,_,_=synthetic_image()
    image=tmp_path/'input.tif';tifffile.imwrite(image,(img*255).astype('uint8'))
    window=MainWindow(autoload=False);window.show();window.load_image(image);window.bottom.setValue(480)
    window.analyze()
    timeout=time.monotonic()+20
    while window.worker.isRunning() and time.monotonic()<timeout:
        app.processEvents();QTest.qWait(20)
    assert not window.worker.isRunning()
    app.processEvents()
    assert len(window.project.rows)>10
    assert not window.project.boundaries_reviewed
    window.mode.setCurrentIndex(window.mode.findData('scale'));app.processEvents()
    for x,y in [(50,430),(150,430)]:
        pos=window.view.mapFromScene(QPointF(x,y))
        QTest.mouseClick(window.view.viewport(),Qt.MouseButton.LeftButton,pos=pos)
    assert len(window.points)==2
    window.scale_length.setValue(10);window.apply_points();window.scale_confirm.setChecked(True)
    assert abs(window.project.k-.1)<.003  # точность клика зависит от экранного масштаба
    window.review.setChecked(True);assert window.project.boundaries_reviewed
    window.mode.setCurrentIndex(window.mode.findData('inner'))
    window.points=[[420,50],[420,430]];window.apply_points()
    assert not window.project.boundaries_reviewed
    assert np.allclose(window.project.inner[51:430,0],420)
    window.method.setCurrentIndex(window.method.findData('normal'));app.processEvents()
    assert all(r['method']=='normal' for r in window.project.rows)
    window.mode.setCurrentIndex(window.mode.findData('exclude'))
    window.add_point(450,100);window.add_point(470,150)
    assert not any(100<=r['q_y']<=150 for r in window.project.rows)
    window.close();app.processEvents()


@pytest.mark.parametrize('turns',[1,3])
def test_top_bottom_manual_edit_and_batch_table(tmp_path,turns):
    app=QApplication.instance() or QApplication([])
    img,_,_=synthetic_image();image=tmp_path/'rotated.tif'
    tifffile.imwrite(image,(np.rot90(img,turns)*255).astype('uint8'))
    p=Project.open(image);p.bottom=p.gray.shape[0];p.analyze()
    window=MainWindow(autoload=False);window.activate_batch_project(p);window.show();app.processEvents()
    frame=p.frame
    window.mode.setCurrentIndex(window.mode.findData('inner'))
    window.points=frame.to_original([[420,50],[420,430]]).tolist();window.apply_points()
    assert np.allclose(frame.to_canonical(p.inner)[51:430,0],420)
    window.open_batch();dialog=window.batch_dialog;dialog.output.setText(str(tmp_path/'output'))
    dialog.add_paths([image]);dialog.start()
    timeout=time.monotonic()+20
    while dialog.worker.isRunning() and time.monotonic()<timeout:
        # qWait удерживает GIL в этой сборке PySide; Python-рендерер в
        # рабочем потоке должен получить время вне Qt-вызова ожидания.
        app.processEvents();time.sleep(.01)
    assert not dialog.worker.isRunning();app.processEvents()
    assert dialog.items[0].project.rows
    dialog.table.selectRow(0);dialog.open_selected()
    assert window.project is dialog.items[0].project
    assert window.orientation.currentData()=='AUTO'
    assert dialog.table.item(0,5).text()=='—'
    window.project.calibration=Calibration([[0,0],[100,0]],50,confirmed=True)
    window.sync_controls();window.update_results()
    assert dialog.table.item(0,5).text()!='—'
    dialog.export()
    assert (tmp_path/'output/comparison.xlsx').exists()
    dialog.close();window.close();app.processEvents()
