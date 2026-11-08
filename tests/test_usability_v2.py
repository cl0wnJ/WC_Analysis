"""Регрессии: вся структура, точечные надписи, номиналы и безопасная прокрутка."""
import copy
from pathlib import Path
import cv2
import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt,QPoint,QPointF
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from image_processing import Calibration,detect_service_marks,suggest_analysis_extent
from statistics import distribution_parameters,format_distribution_parameters
from synthetic_validation import synthetic_image
from workflow import Project
from ui_widgets import SafeComboBox,SafeDoubleSpinBox,SafeSpinBox,SafeTabWidget
from batch_analysis import BatchItem,apply_nominal_length,analyze_batch
from batch_ui import BatchDialog
from gui import MainWindow
from test_quality_control import automatic_project


def test_captions_mask_only_ink_and_preserve_structure_below_old_crop(tmp_path):
    image,s,g=synthetic_image()
    cv2.putText(image,'10um',(445,448),cv2.FONT_HERSHEY_SIMPLEX,.65,1.,2)
    image[404:408,445:510]=1
    path=tmp_path/'overlaid.tif';tifffile.imwrite(path,np.rint(image*255).astype(np.uint8))
    p=Project.open(path,length_um=10)
    assert p.bottom==480 and p.service_rectangles
    assert not p.valid[405,470] and p.valid[470,470]
    p.surface=s;p.inner=g;p.step=5;p.remeasure()
    assert any(row['p_y']>455 for row in p.rows)
    # Буква/линейка внутри отрезка не скрывает наблюдаемые P/G и Q/S.
    assert any(404<=row['p_y']<=407 for row in p.rows)
    assert next(c for c in p.quality_report.checks if c.key=='roi').passed


def test_caption_endpoints_rejected_but_middle_of_segment_is_allowed():
    from measurements import measure
    mask=np.zeros((100,100),bool);mask[40:60,45:55]=True
    rows=measure([[80,0],[80,99]],[[20,0],[20,99]],5,endpoint_mask=mask)
    assert any(40<=row['p_y']<=60 for row in rows)
    mask[40:60,19:22]=True
    rows=measure([[80,0],[80,99]],[[20,0],[20,99]],5,endpoint_mask=mask)
    assert not any(40<=row['p_y']<60 for row in rows)


def test_caption_endpoint_halfpixel_rotation_is_consistent():
    from measurements import measure
    from orientation import Frame
    s=np.array([[80.5,0],[80.5,99]]);g=np.array([[20.5,0],[20.5,99]])
    mask=np.zeros((100,100),bool);mask[40:60,20]=True
    reference=measure(s,g,5,endpoint_mask=mask)
    for side in ('LEFT','TOP','BOTTOM'):
        frame=Frame(mask.shape,side)
        rows=measure(frame.to_canonical(s),frame.to_canonical(g),5,endpoint_mask=frame.image(mask))
        assert len(rows)==len(reference)
        assert np.allclose([r['distance_px'] for r in rows],[r['distance_px'] for r in reference])


def test_bottom_surface_keeps_enough_external_background(tmp_path):
    image,_,_=synthetic_image();image=np.rot90(image,3).copy()
    path=tmp_path/'bottom.tif';tifffile.imwrite(path,np.rint(image*255).astype(np.uint8))
    p=Project.open(path)
    assert p.detected_orientation=='BOTTOM'
    assert 535<p.bottom<=640
    p.analyze();assert p.rows


def test_emg_lambda_and_lognormal_mu_have_correct_meaning_and_units():
    emg={'name':'emg','parameters':[2.,10.,3.]}
    rows={r['name']:r for r in distribution_parameters(emg,'мкм')}
    assert rows['lambda']['value']==pytest.approx(1/6)
    assert rows['lambda']['unit']=='1/мкм' and rows['tau']['value']==6
    assert rows['mu']['value']==10 and rows['sigma']['value']==3
    assert 'λ = ' in format_distribution_parameters(emg,'мкм')
    lognormal={'name':'lognormal','parameters':[.4,0.,float(np.exp(2))]}
    rows={r['name']:r for r in distribution_parameters(lognormal,'px')}
    assert rows['mu_log']['value']==pytest.approx(2.) and rows['sigma_log']['value']==.4
    assert rows['mu_log']['unit']=='безразм.' and rows['median']['unit']=='px'


@pytest.mark.parametrize('kind',['combo','double','integer','tabs'])
def test_wheel_never_changes_controls_even_with_focus(kind):
    app=QApplication.instance() or QApplication([])
    if kind=='combo':
        widget=SafeComboBox();widget.addItems(['Автоматически','Снизу','Сверху']);read=widget.currentIndex
    elif kind=='double':widget=SafeDoubleSpinBox();widget.setValue(10.);read=widget.value
    elif kind=='integer':widget=SafeSpinBox();widget.setValue(20);read=widget.value
    else:
        widget=SafeTabWidget();widget.addTab(SafeComboBox(),'Первый');widget.addTab(SafeComboBox(),'Второй');read=widget.currentIndex
    widget.show();widget.setFocus();app.processEvents();old=read()
    receiver=widget.tabBar() if kind=='tabs' else widget
    event=QWheelEvent(QPointF(10,10),QPointF(receiver.mapToGlobal(QPoint(10,10))),QPoint(),QPoint(0,-120),
                      Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.ScrollUpdate,False)
    QApplication.sendEvent(receiver,event)
    assert read()==old
    if kind=='combo':QTest.keyClick(widget,Qt.Key.Key_Down);assert read()==old+1
    widget.close();app.processEvents()


def test_batch_nominal_applies_all_and_selected_without_common_pixel_size(tmp_path):
    app=QApplication.instance() or QApplication([])
    p=automatic_project(tmp_path);q=copy.deepcopy(p);q.image_path=str(tmp_path/'other.tif')
    q.calibration=Calibration([[10,500],[210,500]],50,confirmed=True)
    p.calibration.confirmed=True;before=p.inner.copy()
    dialog=BatchDialog();dialog.items=[BatchItem(p.image_path,p),BatchItem(q.image_path,q),BatchItem(str(tmp_path/'new.tif'))]
    dialog.refresh_table();dialog.default_scale.setValue(10);dialog.apply_nominal_all()
    assert p.calibration.length_um==10 and q.calibration.length_um==10
    assert p.calibration.um_per_px==.1 and q.calibration.um_per_px==.05
    assert not p.calibration.confirmed and not q.calibration.confirmed
    assert not dialog.nominal_consent.isChecked()
    assert set(dialog.nominals.values())=={10}
    assert np.array_equal(p.inner,before)
    apply_nominal_length(dialog.items,20,{q.image_path})
    assert p.calibration.length_um==10 and q.calibration.length_um==20
    p.calibration.confirmed=True
    assert apply_nominal_length(dialog.items,10,{p.image_path})==0 and p.calibration.confirmed
    dialog.close();app.processEvents()


def test_profile_removed_and_model_parameters_are_accessible(tmp_path):
    app=QApplication.instance() or QApplication([]);p=automatic_project(tmp_path)
    window=MainWindow(autoload=False);window.activate_batch_project(p)
    assert all('вдоль поверхности' not in window.tabs.tabText(i) for i in range(window.tabs.count()))
    dialog=BatchDialog();dialog.items=[BatchItem(p.image_path,p)];dialog.refresh_table()
    for box in dialog.fit_boxes.values():box.setChecked(True)
    dialog.graph_tabs.setCurrentIndex(2);dialog.update_plot()
    assert dialog.graph_tabs.tabText(2)=='Параметры распределений'
    assert any(dialog.parameter_table.item(row,2).text()=='λ' for row in range(dialog.parameter_table.rowCount()))
    assert dialog.export_button.text()=='Экспорт данных пакета'
    dialog.close();window.close();app.processEvents()


def test_legacy_brightness_retry_is_explicit_and_cannot_pass_quality(tmp_path,monkeypatch):
    import neural_model
    image=np.full((180,260),.3,np.float32);image[:,230:]=0
    metadata={'patch_size':64,'train_sources':[],'validation_sources':[],
              'train_groups':['a','b'],'validation_groups':['c'],'validation_dice':.99}
    path=tmp_path/'dummy.wcmodel.npz';path.write_bytes(b'mock');calls=[]
    monkeypatch.setattr(neural_model,'load_checkpoint',lambda *a:(None,metadata,'cpu'))
    def predict(model,roi,patch,device):
        calls.append(roi.copy());prob=np.full(roi.shape,.95,np.float32)
        if len(calls)>1:prob[:,:110]=.05
        return prob
    monkeypatch.setattr(neural_model,'predict_probability',predict)
    result=neural_model.segment_neural(image,180,path,orientation='RIGHT')
    assert len(calls)==2 and calls[1][:,:100].mean()>calls[0][:,:100].mean()
    assert result.diagnostics['legacy_photometry_retry']
    assert not result.diagnostics['segmentation_reliable']


def test_confirmed_project_is_not_bulk_reanalysed_for_extent_change(tmp_path):
    p=automatic_project(tmp_path);p.bottom=400;p.surface=p.surface[:400];p.inner=p.inner[:400];p.remeasure()
    p.boundaries_reviewed=True;p.calibration.confirmed=True
    items=analyze_batch([p.image_path],tmp_path/'output',existing_projects={p.image_path:p},full_structure=True)
    assert items[0].error and items[0].project.bottom==400 and p.bottom==400
