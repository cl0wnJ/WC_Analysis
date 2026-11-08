"""Проверка читаемости, сортировки, 50 файлов, настроек и независимых окон."""
from pathlib import Path
import copy
import numpy as np
import tifffile
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication,QDialog

from app_settings import ApplicationSettings,DEFAULT_SCALE_BAR_UM
from batch_ui import BatchDialog,PATH_ROLE
from batch_analysis import BatchItem
from plot_widgets import PlotPanel
from gui import MainWindow
from image_processing import Calibration
from synthetic_validation import synthetic_image
from workflow import Project
from test_quality_control import automatic_project


def events(app):
    """Обработать отложенную перерисовку, не удерживая GIL блокирующим Qt wait."""
    import time
    for _ in range(4):app.processEvents();time.sleep(.03)


def test_tabs_resize_detach_png_and_persistent_settings(tmp_path):
    app=QApplication.instance() or QApplication([])
    settings=ApplicationSettings(tmp_path/'preferences.ini')
    p=automatic_project(tmp_path)
    dialog=BatchDialog(settings=settings);dialog.items=[BatchItem(p.image_path,p)]
    dialog.refresh_table();dialog.show();dialog.update_plot();events(app)
    assert dialog.graph_tabs.count()==3
    assert dialog.default_scale.value()==DEFAULT_SCALE_BAR_UM
    panel=dialog.comparison_panel
    assert panel.canvas.height()>=350
    assert abs(panel.canvas.figure.bbox.width-panel.canvas.width())<2
    assert abs(panel.canvas.figure.bbox.height-panel.canvas.height())<2
    before=panel.canvas.width();dialog.resize(dialog.width()+220,dialog.height()+100);events(app)
    assert panel.canvas.width()>before
    dialog.update_plot();events(app)
    assert abs(panel.canvas.figure.bbox.height-panel.canvas.height())<2
    panel.canvas.draw()
    renderer=panel.canvas.get_renderer();figure=panel.canvas.figure
    for axes in figure.axes:
        for label in [axes.xaxis.label,axes.yaxis.label,axes.title,*axes.get_xticklabels(),*axes.get_yticklabels()]:
            if not label.get_visible() or not label.get_text():continue
            bounds=label.get_window_extent(renderer)
            assert bounds.x0>=-2 and bounds.y0>=-2
            assert bounds.x1<=figure.bbox.width+2 and bounds.y1<=figure.bbox.height+2
    detached=panel.open_separate();events(app)
    assert isinstance(detached,QDialog) and detached.isVisible()
    independent=detached.findChild(PlotPanel)
    before_title=independent.template.axes[0].get_title()
    dialog.table.selectRow(0);dialog.compare_paths=set();dialog.refresh_table();dialog.update_plot();events(app)
    assert independent.template.axes[0].get_title()==before_title
    assert len(independent.template.axes[0].get_xticklabels())==1
    out=panel.export_to(tmp_path/'figure.png')
    with Image.open(out) as png:assert abs(png.info['dpi'][0]-300)<1
    detached.close()
    dialog.bins.setValue(37);dialog.show_minmax.setChecked(False);dialog.density.setCurrentIndex(1)
    dialog.default_scale.setValue(25);dialog.splitter.setSizes([250,600])
    sizes=dialog.splitter.sizes();size=dialog.size();dialog.close();events(app)
    restored=BatchDialog(settings=ApplicationSettings(tmp_path/'preferences.ini'));restored.show();events(app)
    assert restored.bins.value()==37 and not restored.show_minmax.isChecked()
    assert restored.density.currentIndex()==1 and restored.default_scale.value()==25
    assert abs(restored.width()-size.width())<20
    assert abs(restored.splitter.sizes()[0]-sizes[0])<35
    restored.close()


def test_sorting_keeps_confirmation_and_nominal_bound_to_file(tmp_path):
    app=QApplication.instance() or QApplication([])
    p=automatic_project(tmp_path);q=copy.deepcopy(p);q.image_path=str(tmp_path/'another.tif')
    q.calibration=Calibration([[20,500],[220,500]],50,'auto',False,True,True)
    q.check_quality()
    dialog=BatchDialog();dialog.items=[BatchItem(p.image_path,p),BatchItem(q.image_path,q)]
    dialog.refresh_table();dialog.show();events(app)
    dialog.table.sortItems(5,Qt.SortOrder.DescendingOrder)
    first=dialog.table.item(0,0).data(PATH_ROLE)
    dialog.table.selectRow(0);dialog.confirm_selected()
    chosen=next(i.project for i in dialog.items if i.path==first)
    other=next(i.project for i in dialog.items if i.path!=first)
    assert chosen.boundaries_reviewed and chosen.calibration.confirmed
    assert not other.boundaries_reviewed and not other.calibration.confirmed
    dialog.table.sortItems(0,Qt.SortOrder.AscendingOrder)
    for row in range(dialog.table.rowCount()):
        if dialog.table.item(row,0).data(PATH_ROLE)==other.image_path:
            dialog.table.cellWidget(row,2).setValue(75);break
    assert other.calibration.length_um==75 and chosen.calibration.length_um==50
    dialog.close();events(app)


def test_fifty_files_selection_and_one_canvas_per_tab(tmp_path):
    app=QApplication.instance() or QApplication([])
    p=automatic_project(tmp_path);paths=[]
    # 50 настоящих TIFF-путей; данные синтетические, не экспериментальные WC.
    raw=tifffile.imread(p.image_path)
    for index in range(50):
        path=tmp_path/f'field_{index:02}.tif';tifffile.imwrite(path,raw);paths.append(path)
    dialog=BatchDialog();dialog.add_paths(paths)
    assert len(dialog.items)==50 and all(dialog.table.cellWidget(row,2).value()==50 for row in range(50))
    for item in dialog.items:
        opened=Project.open(item.path,length_um=50)
        assert opened.calibration.length_px==100
        # Профили известного контрольного кадра позволяют проверить именно
        # таблицу/график 50 файлов без 50 повторов одинаковой сегментации.
        item.project=copy.deepcopy(p);item.project.image_path=item.path
    dialog.refresh_table();dialog.show();dialog.update_plot();events(app)
    axes=dialog.comparison_panel.canvas.figure.axes[0]
    assert len(axes.get_xticklabels())==50
    assert all(abs(label.get_rotation())>0 for label in axes.get_xticklabels())
    dialog.table.selectRow(12);dialog.compare_selected();events(app)
    assert len(dialog.plotted_items())==1
    dialog.graph_tabs.setCurrentIndex(1);events(app)
    assert dialog.distribution_panel.canvas.height()>=350
    dialog.graph_tabs.setCurrentIndex(2);events(app)
    assert dialog.parameter_table.rowCount()==2
    assert {dialog.parameter_table.item(row,2).text() for row in range(2)}=={'μ','σ'}
    dialog.close();events(app)
