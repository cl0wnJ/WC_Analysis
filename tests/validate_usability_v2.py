"""Проверка U-5/R-3 и текущего интерфейса, с экспортом только в новую папку."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PySide6.QtWidgets import QApplication

from app_settings import ApplicationSettings
from batch_analysis import BatchItem,comparison_record
from batch_ui import BatchDialog
from gui import MainWindow
from image_processing import sha256
from measurements import resample_polyline,project_points
from neural_data import import_red_annotation,inner_from_fine_mask,sample_mask
from neural_model import load_checkpoint,predict_probability
from orientation import Frame
from segmentation import detect_surface
from visualization import save_figure
from workflow import Project,export_results,write_json


def settle(app: QApplication) -> None:
    """Обработать отложенную отрисовку и изменения размеров Qt."""
    for _ in range(6):app.processEvents();time.sleep(.04)


def errors(a: np.ndarray,b: np.ndarray) -> dict[str,float]:
    """Симметричное отклонение контуров, равномерно выбранных по дуге 1 px."""
    p,_=resample_polyline(a,1);q,_=resample_polyline(b,1)
    values=np.r_[project_points(p,b)[1],project_points(q,a)[1]]
    return {'mean_symmetric_px':float(values.mean()),'p95_px':float(np.percentile(values,95))}


def validate(photo_root: str|Path,model: str|Path,output: str|Path) -> dict[str,Any]:
    """Проверить реально полученные границы, маски, экспорт и окна."""
    photos=Path(photo_root);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    cases=[('U-5',photos/'1-3_250 grad-min/U-5.tif'),('R-3',photos/'1-3_250 grad-min/R-3.tif'),
           ('D-4',photos/'1-2_150 grad-min/D-4.tif')]
    projects=[];report=[]
    for name,path in cases:
        before=sha256(path);p=Project.open(path,length_um=10);p.segmentation_backend='neural'
        p.model_path=str(Path(model).resolve());p.neural_device='cuda';p.analyze()
        folder=export_results(p,out/name);projects.append(BatchItem(p.image_path,p,output=str(folder.resolve())))
        entry={'file':name,'bottom':p.bottom,'source_sha256':before,'source_unchanged':sha256(path)==before,
               'service_boxes':p.service_rectangles,'measurements':len(p.rows),
               'measurements_below_844':sum(row['p_y']>844 for row in p.rows),'review_state':p.review_state,
               'scale_candidate_um_per_px':p.calibration.um_per_px if p.calibration else None,
               'scale_confirmed':bool(p.calibration and p.calibration.confirmed),
               'boundary_y_max':float(p.inner[:,1].max()),'model_training_image':p.diagnostics.get('model_training_image'),
               'max_segment_length_error_px':float(max(abs(row['distance_px']-np.hypot(row['p_x']-row['q_x'],row['p_y']-row['q_y'])) for row in p.rows))}
        assert not (folder/'thickness.png').exists()
        if name in ('U-5','D-4'):
            reference=import_red_annotation(path,photos/(name+'.tif'),None,length_um=10)
            entry['training_reference_error']=errors(p.inner,reference.inner)
            if name=='U-5':
                fig=Figure(figsize=(17,7.5),constrained_layout=True);FigureCanvasAgg(fig)
                for index,axis in enumerate(fig.subplots(1,2)):
                    axis.imshow(p.gray,cmap='gray',vmin=0,vmax=1)
                    axis.plot(reference.inner[:,0],reference.inner[:,1],color='magenta',lw=1.2,label='Линия пользователя')
                    if index:
                        axis.plot(p.inner[:,0],p.inner[:,1],color='deepskyblue',lw=1,label='Нейросеть')
                        axis.plot(p.surface[:,0],p.surface[:,1],color='red',lw=.8,label='Поверхность')
                    axis.set_title('Разметка пользователя' if not index else 'Нормировка яркости + дообученная модель')
                    axis.set(xlabel='x, px',ylabel='y, px');axis.legend(loc='lower left',fontsize=8)
                fig.suptitle('U-5: кадр использован для дообучения; независимая точность не оценена.')
                save_figure(fig,out/'U5_comparison.png');fig.clear()
        report.append(entry)
    # Точная техническая репродукция отказа прежней модели на исходном U-5:
    # та же сеть и старый вход без коррекции яркости, при старой обрезке 844.
    legacy=ROOT/'models/D4_experimental.wcmodel.npz';before_status='не проверялся'
    if legacy.exists():
        p=projects[0].project;frame=Frame((844,1280),'TOP');roi=frame.image(p.gray[:844])
        surface,_=detect_surface(roi,len(roi));network,meta,device=load_checkpoint(legacy,'cuda')
        probability=predict_probability(network,roi,int(meta['patch_size']),device)
        try:inner_from_fine_mask((probability<.5)&sample_mask(surface,roi.shape));before_status='контур построен'
        except ValueError as exc:before_status=str(exc)
    app=QApplication.instance() or QApplication([])
    settings=ApplicationSettings(out/'ui_preferences.ini');window=MainWindow(autoload=False,settings=settings)
    window.activate_batch_project(projects[1].project);window.resize(1580,1050);window.show();window.fit();settle(app)
    window.grab().save(str(out/'main_full_structure.png'))
    window.tabs.setCurrentIndex(1);settle(app);window.grab().save(str(out/'main_histogram.png'))
    window.open_batch();dialog=window.batch_dialog;dialog.items=projects
    dialog.output.setText(str(out/'package_export'));dialog.resize(1760,1120);dialog.refresh_table();dialog.show();settle(app)
    dialog.grab().save(str(out/'batch_comparison.png'))
    dialog.graph_tabs.setCurrentIndex(1)
    for box in dialog.fit_boxes.values():box.setChecked(True)
    dialog.histogram_file.setCurrentIndex(0);dialog.update_plot();settle(app)
    dialog.grab().save(str(out/'batch_histogram.png'))
    dialog.graph_tabs.setCurrentIndex(2);dialog.update_plot();settle(app)
    dialog.grab().save(str(out/'batch_parameters.png'))
    assert any(dialog.parameter_table.item(row,2).text()=='λ' for row in range(dialog.parameter_table.rowCount()))
    dialog.close();window.close();settle(app)
    result={'cases':report,'legacy_u5_without_photometry':before_status,
            'model_sha256':sha256(model),'note':'U-5 и D-4 обучающие примеры. Обводка R-3 отмечает область интереса, не эталон G; в обучение не включалась.'}
    write_json(out/'validation_report.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--photo-root',required=True)
    parser.add_argument('--model',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    result=validate(args.photo_root,args.model,args.output)
    print(json.dumps(result,ensure_ascii=True,indent=2))
