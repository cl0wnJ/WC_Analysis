"""Визуальная проверка интерфейса без открытия окна на рабочем столе."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from gui import MainWindow
from workflow import Project
from batch_analysis import restore_batch

root=Path(__file__).resolve().parents[1]
app=QApplication([]);window=MainWindow(autoload=False)
batch=root/'results/orientation_batch/batch.json'
if batch.exists():
    items=restore_batch(batch)
    p=next(item.project for item in items if item.project and item.project.detected_orientation=='TOP')
    window.activate_batch_project(p);window.show();app.processEvents();window.fit();QTest.qWait(100)
    window.grab().save(str(root/'results/orientation_validation/interface.png'))
    window.open_batch();dialog=window.batch_dialog;dialog.items=items;dialog.output.setText(str(batch.parent))
    dialog.refresh_table();dialog.update_plot();app.processEvents();QTest.qWait(100)
    dialog.grab().save(str(root/'results/orientation_validation/batch_interface.png'));dialog.close()
else:
    window.project=Project.restore(root/'results/guided/project.json')
    window.sync_controls();window.set_image();window.update_results();window.show()
    app.processEvents();window.fit();QTest.qWait(100)
    window.grab().save(str(root/'results/interface.png'))
window.close()
