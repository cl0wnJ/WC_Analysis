"""Отдельная проверка геометрии и сегментации на известных синтетических данных.

Не является верификацией фазовой/зеренной границы реального WC.
"""
from typing import Any
from numpy.typing import NDArray
from pathlib import Path
import json
import csv
import numpy as np
from scipy import ndimage as ndi
from measurements import measure,Measurement
from segmentation import segment
from image_processing import as_uint8
from visualization import overlay_figure,save_figure
import cv2


def synthetic_image(kind: str="parallel",seed: int=42,pores: bool=False) -> tuple[NDArray[np.float32],NDArray[np.float64],NDArray[np.float64]]:
    """Синтезировать шумовую текстуру с известными S/G, без подмены реального WC."""
    rng=np.random.default_rng(seed)
    h,w=480,640; yy=np.arange(h,dtype=float)
    if kind=="inclined":
        slope=.3; sx=490+slope*(yy-h/2); gx=sx-100*np.sqrt(1+slope*slope)
    elif kind=="curved":
        # Дуги концентрических окружностей: точная толщина по радиусу 90 px.
        cy=h/2;cx=-220.; radius=800.
        sx=cx+np.sqrt(radius**2-(yy-cy)**2)
        gx=cx+np.sqrt((radius-90)**2-(yy-cy)**2)
    elif kind=="rough":
        sx=np.full(h,535.);gx=sx-110-18*np.sin(yy/23)-10*np.cos(yy/9)
    else:
        sx=np.full(h,535.);gx=sx-110
    x=np.arange(w)[None,:]
    coarse=ndi.gaussian_filter(rng.normal(size=(h,w)),10)
    coarse=coarse/max(coarse.std(),1e-9)*.07
    fine=ndi.gaussian_filter(rng.normal(size=(h,w)),.7)
    fine=fine/max(fine.std(),1e-9)*.08
    img=np.where(x<gx[:,None],.47+fine,.5+coarse)
    img+=rng.normal(0,.007,(h,w))
    if pores:
        # Изолированные круглые поры: известные дефекты, не зёрна.
        for _ in range(180):
            px=int(rng.integers(10,520));py=int(rng.integers(5,h-5))
            cv2.circle(img,(px,py),int(rng.integers(1,4)),.01,-1)
    img[x>=sx[:,None]]=0
    return np.clip(img,0,1).astype(np.float32),np.column_stack((sx,yy)),np.column_stack((gx,yy))


def validate(output: str|Path) -> list[dict[str,Any]]:
    """Раздельно оценить ошибку геометрии и сегментации для пяти геометрий."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report=[]
    for kind in ("parallel","inclined","curved","rough","pores"):
        img,s,g=synthetic_image("parallel" if kind=="pores" else kind,pores=kind=="pores")
        exact=measure(s,g,10,"euclidean")
        # Обрезка концов, где ограниченная область зрения меняет минимум.
        interior=[r for r in exact if 60<r['p_y']<420 and not r['endpoint']]
        expected=90 if kind=="curved" else (100 if kind=="inclined" else 110)
        if kind=="rough":
            errors=[abs(r['distance_px']-(535-r['p_x'])) for r in interior]
        else:
            errors=[abs(r['distance_px']-expected) for r in interior]
        normal_exact=[r for r in measure(s,g,10,'normal') if 60<r['p_y']<420 and not r['endpoint']]
        normal_errors=[abs(r['distance_px']-(535-r['p_x'] if kind=='rough' else expected)) for r in normal_exact]
        result=segment(img,bottom=img.shape[0])
        calculated=measure(result.surface,result.inner,10,"euclidean")
        normal_calculated=[r for r in measure(result.surface,result.inner,10,'normal') if 60<r['p_y']<420 and not r['endpoint']]
        # Ошибки границ в координатах x(y): это другая метрика, не толщина.
        serr=np.abs(result.surface[50:-50,0]-s[50:-50,0])
        gerr=np.abs(result.inner[50:-50,0]-g[50:-50,0])
        selected=[r for r in calculated if 60<r['p_y']<420 and not r['endpoint']]
        def truth_at(r: Measurement) -> float:
            """Истинное расстояние в заданной контрольной геометрии, в пикселях."""
            if kind=="rough": return 535-r['p_x']
            return expected
        # Для неровной G истинная толщина берётся по известной G на той же y.
        if kind=="rough":
            thickness_errors=[abs(r['distance_px']-np.interp(r['p_y'],g[:,1],535-g[:,0])) for r in selected]
        else:
            thickness_errors=[abs(r['distance_px']-truth_at(r)) for r in selected]
        normal_thickness_errors=[abs(r['distance_px']-(np.interp(r['q_y'],g[:,1],535-g[:,0]) if kind=='rough' else expected)) for r in normal_calculated]
        entry={"case":kind,"geometry_N":len(interior),"geometry_max_error_px":max(errors),
               "normal_geometry_N":len(normal_exact),"normal_geometry_max_error_px":max(normal_errors),
               "surface_median_x_error_px":float(np.median(serr)),
               "inner_median_x_error_px":float(np.median(gerr)),
               "segmented_thickness_MAE_px":float(np.mean(thickness_errors)) if thickness_errors else None,
               "normal_segmented_thickness_MAE_px":float(np.mean(normal_thickness_errors)) if normal_thickness_errors else None,
               "segmentation_note":"Синтетическая текстура; не оценка точности для реального WC."}
        report.append(entry)
        cv2.imencode('.png',as_uint8(img))[1].tofile(output/f"{kind}_input.png")
        fig=overlay_figure(img,result.surface,result.inner,calculated,status=f"СИНТЕТИКА: {kind}")
        save_figure(fig,output/f"{kind}_overlay.png",120);fig.clear()
    (output/"validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with (output/"validation.csv").open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(report[0]));writer.writeheader();writer.writerows(report)
    return report


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='results/synthetic')
    print(json.dumps(validate(parser.parse_args().output),ensure_ascii=False,indent=2))
