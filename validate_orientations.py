"""Воспроизводимая проверка поворотов и доступных реальных SEM-файлов."""
from pathlib import Path
from typing import Any
import argparse
import numpy as np
import tifffile
from image_processing import Calibration,sha256
from orientation import Frame
from workflow import Project,write_json
from measurements import project_points
from synthetic_validation import synthetic_image
from batch_analysis import BatchItem
from visualization import comparison_figure,save_figure


def validate(output: str|Path) -> tuple[list[dict[str,Any]],list[dict[str,Any]]]:
    """Проверить физическую инвариантность поворотов и доступные исходные SEM."""
    root=Path(__file__).resolve().parent;out=Path(output);out.mkdir(parents=True,exist_ok=True)
    image,_,_=synthetic_image('curved',pores=True)
    references={};rotations=[];items=[]
    for turns,side in enumerate(('RIGHT','TOP','LEFT','BOTTOM')):
        path=out/f'synthetic_{side}.tif'
        tifffile.imwrite(path,np.rot90(image,turns).copy())
        p=Project.open(path);p.bottom=p.gray.shape[0]
        p.calibration=Calibration([[0,0],[100,0]],25,'synthetic_known_pixel_size',True)
        p.analyze();entry={'turns_ccw':turns,'side':p.detected_orientation,'shape':list(p.gray.shape),'um_per_px':p.k}
        assert p.detected_orientation==side
        for method in ('euclidean','normal'):
            p.method=method;p.remeasure();values=p.values()
            if turns==0:references[method]=values
            error=float(np.max(abs(values-references[method])))
            assert error<1e-8
            entry[method]={'N':len(values),'mean_um':float(values.mean()),'max_difference_vs_0deg_um':error}
        rotations.append(entry)
        p.method='euclidean';p.remeasure();items.append(BatchItem(str(path.resolve()),p))
    write_json(out/'rotation_invariance.json',{'kind':'SYNTHETIC','note':'Один образец; одинаковый известный размер пикселя, повороты без интерполяции. Не экспериментальные данные WC.','cases':rotations})
    fig=comparison_figure(items);fig.suptitle('СИНТЕТИКА: один образец, повороты 0°, 90°, 180°, 270°')
    save_figure(fig,out/'synthetic_comparison.png');fig.clear()
    checks=[]
    expected={'R-2.tif':'RIGHT','R-1.tif':'RIGHT','L-2.tif':'LEFT','U-1_LQ.tif':'TOP','D-0(1).tif':'BOTTOM'}
    for name,side in expected.items():
        path=root/name
        if not path.exists():
            checks.append({'file':name,'available':False,'note':'Файл отсутствует; результаты не подставлялись.'});continue
        before=sha256(path);p=Project.open(path,10 if name=='R-2.tif' else 50);p.analyze()
        assert p.detected_orientation==side
        q=np.array([[r['q_x'],r['q_y']] for r in p.rows])
        _,errors,_,_=project_points(q,p.surface)
        assert errors.max()<1e-8
        assert all(r['distance_px']>0 for r in p.rows)
        assert sha256(path)==before
        checks.append({'file':name,'available':True,'sha256_before_after':before,'orientation':p.detected_orientation,
                       'orientation_scores':p.diagnostics.get('orientation_scores'),
                       'bar_length_px':p.calibration.length_px if p.calibration else None,
                       'nominal_um':p.calibration.length_um if p.calibration else None,
                       'scale_confirmed':p.k is not None,'N_candidate_measurements':len(p.rows),
                       'max_Q_to_surface_error_px':float(errors.max()),
                       'surface_y_range':[float(p.surface[:,1].min()),float(p.surface[:,1].max())],
                       'segmentation_reliable':p.diagnostics.get('segmentation_reliable'),
                       'warnings':p.warnings,'status':p.status})
    write_json(out/'real_checks.json',checks)
    return rotations,checks


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='results/orientation_validation')
    rotations,checks=validate(parser.parse_args().output)
    print('Rotation cases:',len(rotations),'Available SEM files:',sum(c['available'] for c in checks))
