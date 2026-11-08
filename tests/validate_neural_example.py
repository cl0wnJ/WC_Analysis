"""Сверка с пользовательской линией на обучающем кадре, не внешняя валидация."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from image_processing import sha256
from measurements import resample_polyline,project_points
from neural_data import import_red_annotation
from neural_model import load_checkpoint,hardware_info
from visualization import overlay_figure,save_figure
from workflow import Project,write_json


def boundary_error(contour: np.ndarray,reference: np.ndarray) -> dict[str,float]:
    """Симметричные расстояния между линиями с равномерным шагом 1 px по дуге."""
    p,_=resample_polyline(contour,1.);q,_=resample_polyline(reference,1.)
    _,a,_,_=project_points(p,reference);_,b,_,_=project_points(q,contour)
    values=np.r_[a,b]
    return {'mean_symmetric_distance_px':float(values.mean()),'p95_distance_px':float(np.percentile(values,95)),
            'max_distance_px':float(values.max())}


def validate(raw: str|Path,marked: str|Path,model_path: str|Path,output: str|Path) -> dict[str,Any]:
    """Пересчитать только новый пример; исходники и прежние результаты не менять."""
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    before={str(raw):sha256(raw),str(marked):sha256(marked)}
    reference=import_red_annotation(raw,marked,None,length_um=10)
    old=Project.open(raw,length_um=10);old.analyze()
    neural=Project.open(raw,length_um=10);neural.segmentation_backend='neural'
    neural.model_path=str(Path(model_path).resolve());neural.neural_device='cuda';neural.analyze()
    _,metadata,_=load_checkpoint(model_path,'cpu')
    old_errors=boundary_error(old.inner,reference.inner);new_errors=boundary_error(neural.inner,reference.inner)
    fig=Figure(figsize=(18,8),constrained_layout=True);FigureCanvasAgg(fig)
    for ax,project,title,error in zip(fig.subplots(1,2),(old,neural),
              ('Прежний текстурный поиск','U-Net: тот же обучающий кадр'),(old_errors,new_errors)):
        ax.imshow(project.gray,cmap='gray',vmin=0,vmax=1)
        ax.plot(reference.inner[:,0],reference.inner[:,1],color='magenta',lw=1.2,label='Разметка пользователя')
        ax.plot(project.inner[:,0],project.inner[:,1],color='deepskyblue',lw=.9,label='Найденная G')
        ax.plot(project.surface[:,0],project.surface[:,1],color='red',lw=.8,label='Поверхность S')
        ax.set_title(title+f"\nСреднее симметричное расстояние до линии: {error['mean_symmetric_distance_px']:.2f} px",fontsize=11)
        ax.set(xlabel='x, px',ylabel='y, px');ax.legend(loc='lower left',fontsize=8)
    fig.suptitle('D-4: подгонка к предоставленной разметке. Один кадр; независимой проверки модели нет.',fontsize=13)
    save_figure(fig,out/'boundary_comparison.png',300);fig.clear()
    figure=overlay_figure(neural.gray,neural.surface,neural.inner,neural.rows,None,
                          'U-Net: ОБУЧАЮЩИЙ КАДР; модель не прошла независимую проверку')
    save_figure(figure,out/'neural_overlay.png',120);figure.clear()
    figure=Figure(figsize=(9,4.5),constrained_layout=True);FigureCanvasAgg(figure);axis=figure.add_subplot(111)
    axis.plot([r['epoch'] for r in metadata['history']],[r['loss'] for r in metadata['history']],label='Обучающий loss')
    axis.set(xlabel='Эпоха',ylabel='BCE + Dice loss',title='Обучение на одной разметке; validation Dice не определена')
    axis.grid(alpha=.2);axis.legend();save_figure(figure,out/'training_history.png');figure.clear()
    neural.save(out/'neural_project.json')
    report={'note':'Обучающий кадр использован для подгонки; указанные ошибки не оценивают перенос на новые SEM.',
            'branch':'feature/neural-boundaries','raw_sha256':before[str(raw)],'annotation_sha256':before[str(marked)],
            'model_sha256':sha256(model_path),'hardware':hardware_info(),
            'scale_bar_candidate_px':neural.calibration.length_px if neural.calibration else None,
            'scale_bar_nominal_from_visible_label_um':10,'scale_confirmed':False,
            'old_boundary_error':old_errors,'training_image_boundary_error':new_errors,
            'model_validation_dice':metadata['validation_dice'],'training':metadata,
            'review_state':neural.review_state,'boundaries_reviewed':neural.boundaries_reviewed,
            'quality_warnings':neural.quality_report.warnings,'N_px_measurements':len(neural.rows),
            'source_files_unchanged':all(sha256(path)==digest for path,digest in before.items())}
    write_json(out/'validation_report.json',report)
    assert report['source_files_unchanged'] and not neural.boundaries_reviewed
    assert metadata['validation_dice'] is None
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--raw',required=True);parser.add_argument('--marked',required=True)
    parser.add_argument('--model',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    report=validate(args.raw,args.marked,args.model,args.output)
    print(json.dumps({key:report[key] for key in ('old_boundary_error','training_image_boundary_error','model_validation_dice','source_files_unchanged')},indent=2))
