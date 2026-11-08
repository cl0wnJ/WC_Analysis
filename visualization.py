"""Научные графики: координаты отрезков совпадают с CSV, без перерисовки данных."""
from __future__ import annotations
from collections.abc import Sequence
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Polygon
from scipy import stats as spstats
from typing import TYPE_CHECKING,Any
from numpy.typing import ArrayLike,NDArray
from measurements import Measurement
from statistics import MODEL_LABELS,format_distribution_parameters
import textwrap

if TYPE_CHECKING:
    from batch_analysis import BatchItem


def _figure(size: tuple[float,float]=(9,5)) -> tuple[Figure,Axes]:
    """Один холст с constrained_layout для подписей и изменения размера."""
    fig = Figure(figsize=size, constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig, fig.add_subplot(111)


def overlay_figure(gray: NDArray,surface: NDArray,inner: NDArray,rows: Sequence[Measurement],
                   k: float|None=None,status: str="ПРЕДВАРИТЕЛЬНО",rectangles: Sequence[Sequence[float]]=()) -> Figure:
    """Наложить исходные P–Q и контуры без изменения масштаба оригинала."""
    h,w = gray.shape
    fig = Figure(figsize=(w/120,h/120),dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0,0,1,1])
    ax.imshow(gray,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
    if len(surface) and len(inner):
        ax.add_patch(Polygon(np.vstack([surface,inner[::-1]]),color="cyan",alpha=.16))
        ax.plot(surface[:,0],surface[:,1],"r-",lw=1.1,label="Поверхность S")
        ax.plot(inner[:,0],inner[:,1],color="dodgerblue",lw=1.2,label="Граница G")
    for i,row in enumerate(rows):
        ax.plot([row["p_x"],row["q_x"]],[row["p_y"],row["q_y"]],color="lime",lw=.65,alpha=.8)
        if i % max(1,len(rows)//8) == 0:
            val = row["distance_px"]*(k if k is not None else 1)
            ax.text((row['p_x']+row['q_x'])/2,(row['p_y']+row['q_y'])/2,
                    f"{val:.2f} {'мкм' if k is not None else 'px'}",color="yellow",fontsize=7,
                    bbox=dict(facecolor="black",alpha=.65,pad=1,edgecolor="none"))
    for x0,y0,x1,y1 in rectangles:
        ax.add_patch(Polygon([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],facecolor="orange",alpha=.3))
    method = "по нормали S → G" if rows and rows[0]['method']=='normal' else "кратчайшее G → S"
    ax.text(.01,.99,status+' · '+method,transform=ax.transAxes,va="top",color="yellow",fontsize=9,
            bbox=dict(facecolor="black",alpha=.8,pad=3))
    ax.set_xlim(-.5,w-.5); ax.set_ylim(h-.5,-.5); ax.set_axis_off()
    return fig


def thickness_figure(rows: Sequence[Measurement],k: float|None=None,status: str="Предварительно до проверки границ") -> Figure:
    """Построить d вдоль дуги S; коэффициент k одинаков для обеих осей."""
    fig,ax = _figure()
    unit = "мкм" if k is not None else "px"; scale = k if k is not None else 1
    if rows:
        # Сортировка для графика; CSV сохраняет исходный порядок выборки.
        order = np.argsort([r['surface_arc_px'] for r in rows])
        x = np.array([r['surface_arc_px'] for r in rows])[order]*scale
        d = np.array([r['distance_px'] for r in rows])[order]*scale
        ax.plot(x,d,"o-",ms=3,lw=.8)
    ax.set(xlabel=f"Длина дуги поверхности от её начала, {unit}",ylabel=f"Толщина, {unit}",
           title="Локальная толщина слоя\n"+status)
    ax.grid(alpha=.25)
    return fig


def histogram_figure(values: ArrayLike,k: float|None=None,fits: Sequence[dict[str,Any]]=(),
                     status: str="Предварительно до проверки границ",*,bins: int=20,density: bool=True) -> Figure:
    """Гистограмма одного поля и аппроксимации в той же нормировке.

    В режиме частот гладкая PDF умножается на N·Δd; иначе её размерность
    отличалась бы от столбцов гистограммы. При плотности площадь равна 1.
    """
    fig,ax = _figure()
    a = np.asarray(values,float)
    if len(a):
        _,edges,_=ax.hist(a,bins=bins if np.ptp(a)>0 else 1,density=density,alpha=.45,color="steelblue",label="Измерения")
        ax.axvline(a.mean(),color='firebrick',ls='--',lw=1.2,label=f'Среднее {a.mean():.3g}')
        ax.axvline(np.median(a),color='black',ls=':',lw=1.4,label=f'Медиана {np.median(a):.3g}')
        if np.ptp(a)>0:
            xx = np.linspace(max(0,a.min()-.2*np.ptp(a)),a.max()+.2*np.ptp(a),400)
            for fit in fits:
                params = fit.get('parameters')
                dist = {'normal':spstats.norm,'lognormal':spstats.lognorm,'emg':spstats.exponnorm}.get(fit['name'])
                if params and dist:
                    multiplier=1 if density else len(a)*float(np.mean(np.diff(edges)))
                    # Параметры разбиваются по строкам, чтобы EMG не сжимала ось.
                    parameter_lines=format_distribution_parameters(fit,'мкм' if k is not None else 'px',separator='\n')
                    ax.plot(xx,dist.pdf(xx,*params)*multiplier,label=MODEL_LABELS.get(fit['name'],fit['name'])+'\n'+parameter_lines)
        ax.legend()
    unit = "мкм" if k is not None else "px"
    ax.set(xlabel=f"Толщина, {unit}",ylabel=f"Плотность, 1/{unit}" if density else 'Частота, число отсчётов',
           title="Распределение локальной толщины\n"+'\n'.join(textwrap.wrap(status,90)))
    ax.grid(alpha=.2)
    return fig


def save_figure(fig: Figure,path: str|Path,dpi: int=300) -> None:
    """Сохранить научный PNG в 300 DPI; размер исходной разметки задаётся отдельно."""
    fig.savefig(Path(path),dpi=dpi)


def comparable_items(items: Sequence[BatchItem]) -> list[BatchItem]:
    """Допустить физическое сравнение после автоуспеха или ручной проверки.

    Неизвестные коэффициенты никогда не заменяются общим значением.
    Ненадёжная непроверенная G и геометрические ошибки исключаются.
    """
    accepted=[]
    for item in items:
        p=item.project
        if p is None or not p.rows or item.error:
            continue
        report=p.check_quality()
        if p.display_k is not None and not report.has_errors and (report.passed or p.boundaries_reviewed):
            accepted.append(item)
    return accepted


def _draw_comparison(ax: Axes,items: Sequence[BatchItem],show_minmax: bool=True) -> None:
    """Рисовать отдельные средние, SD и медианы, не соединяя поля линией."""
    usable=comparable_items(items)
    if not usable:
        ax.text(.5,.5,'Нет данных с допустимой калибровкой и границами.\nПодробности — в таблице и отчёте автопроверки.',
                ha='center',va='center',transform=ax.transAxes,wrap=True)
    for i,item in enumerate(usable):
        p=item.project;a=p.values(preview=True)
        color='seagreen' if p.boundaries_reviewed and p.calibration.confirmed else 'steelblue'
        if show_minmax:
            ax.vlines(i,a.min(),a.max(),color=color,alpha=.23,lw=5,label='Min/max' if i==0 else None)
        ax.errorbar(i,a.mean(),yerr=a.std(ddof=1) if len(a)>1 else 0,fmt='o',linestyle='none',
                    color=color,capsize=4,label='Среднее ± SD' if i==0 else None)
        ax.plot(i,np.median(a),marker='D',ms=4,color='darkorange',linestyle='none',label='Медиана' if i==0 else None)
    labels=[Path(item.path).name+(' *' if not item.project.boundaries_reviewed else '') for item in usable]
    rotation=70 if len(labels)>20 else (45 if len(labels)>7 else 0)
    ax.set_xticks(range(len(labels)),labels,rotation=rotation,ha='right' if rotation else 'center',fontsize=8 if len(labels)>20 else 10)
    ax.set(xlabel='SEM-снимок',ylabel='Толщина слоя WC, мкм',title='Сравнение толщины по полям зрения\n* предварительные границы; интервалы показывают SD, не погрешность среднего')
    ax.grid(axis='y',alpha=.25)
    if usable:ax.legend(loc='best',fontsize=9)


def comparison_thickness_figure(items: Sequence[BatchItem],*,show_minmax: bool=True) -> Figure:
    """Самостоятельный холст сравнения, пригодный для ≥50 имён файлов."""
    fig,ax=_figure((max(11,min(24,len(items)*.35)),6.5))
    _draw_comparison(ax,items,show_minmax)
    return fig


def distributions_figure(items: Sequence[BatchItem],*,bins: int=20,density: bool=True,models: Sequence[str]=()) -> Figure:
    """Наложить выбранные распределения в мкм; одно поле — отдельная гистограмма.

    Для больших коллекций поля выбираются в таблице. Интервалы каждого поля
    определяются независимо; локальные измерения не объединяются в выборку.
    """
    usable=comparable_items(items)
    if len(usable)==1:
        item=usable[0];p=item.project
        from statistics import fit_distributions
        fits=fit_distributions(p.values(preview=True),p.independent,models=models) if models else []
        fig=histogram_figure(p.values(preview=True),p.display_k,fits,
                             Path(item.path).name+' · '+p.status,bins=bins,density=density)
        return fig
    fig,ax=_figure((11,6))
    if not usable:
        ax.text(.5,.5,'Выберите снимки с допустимой калибровкой.\nБез неё межполевое сравнение в мкм не выполняется.',ha='center',va='center',transform=ax.transAxes)
    elif len(usable)>8:
        ax.text(.5,.5,'Для читаемого наложения выберите не более 8 снимков.\nИндивидуальные гистограммы доступны для всех файлов.',ha='center',va='center',transform=ax.transAxes)
    else:
        from statistics import fit_distributions
        for index,item in enumerate(usable):
            p=item.project;a=p.values(preview=True);color=f'C{index}'
            _,edges,_=ax.hist(a,bins=bins,density=density,histtype='step',lw=1.5,
                            label=Path(item.path).name+(' *' if not p.boundaries_reviewed else ''),color=color)
            ax.axvline(a.mean(),color=color,ls='--',lw=.8)
            ax.axvline(np.median(a),color=color,ls=':',lw=.8)
            for fit in fit_distributions(a,p.independent,models=models) if models else []:
                if fit['name'] not in models or not fit['parameters']:continue
                dist={'normal':spstats.norm,'lognormal':spstats.lognorm,'emg':spstats.exponnorm}[fit['name']]
                x=np.linspace(max(0,a.min()-.1*np.ptp(a)),a.max()+.1*np.ptp(a),250)
                multiplier=1 if density else len(a)*float(np.mean(np.diff(edges)))
                ax.plot(x,dist.pdf(x,*fit['parameters'])*multiplier,color=color,lw=.8,alpha=.6,
                        label=Path(item.path).name+' '+MODEL_LABELS[fit['name']])
        ax.legend(fontsize=8,ncol=2 if len(usable)>3 else 1)
    ax.set(xlabel='Толщина слоя WC, мкм',ylabel='Плотность вероятности, 1/мкм' if density else 'Частота, число отсчётов',
           title='Распределения выбранных полей\nПунктир — среднее; точки — медиана; * предварительные границы')
    ax.grid(alpha=.2)
    return fig


def comparison_figure(items: Sequence[BatchItem]) -> Figure:
    """Совместимый сводный файл экспорта; в интерфейсе используются вкладки.

    Этот холст оставлен для прежних команд и отчётов. Отдельные рисунки
    comparison_thickness_figure/distributions_figure не сжимают два графика.
    """
    fig=Figure(figsize=(11,7),constrained_layout=True);FigureCanvasAgg(fig)
    ax,dist=fig.subplots(2,1)
    usable=comparable_items(items)
    if not usable:
        for subplot in (ax,dist):
            subplot.text(.5,.5,'Нет данных с подтверждённым масштабом\nи допустимыми границами для сравнения',ha='center',va='center',transform=subplot.transAxes)
        ax.set_title('Сравнение снимков: требуется проверка калибровки и контуров')
    for i,item in enumerate(usable):
        p=item.project;a=p.values(preview=True);label=Path(item.path).name+('' if p.boundaries_reviewed else ' *')
        color=f'C{i%10}'
        ax.errorbar(i,a.mean(),yerr=a.std(ddof=1) if len(a)>1 else 0,fmt='o',color=color,capsize=5)
        ax.plot([i,i],[a.min(),a.max()],color=color,alpha=.3,lw=5)
        ax.plot(i,np.median(a),'_',color='black',ms=15)
        dist.hist(a,bins='fd' if np.ptp(a)>0 else 1,density=True,histtype='step',lw=1.5,label=label,color=color)
    ax.set_xticks(range(len(usable)),[Path(item.path).name+(' *' if not item.project.boundaries_reviewed else '') for item in usable])
    ax.set(ylabel='Толщина, мкм',title='Среднее ± SD; чёрная отметка — медиана; полоса — min/max\n* предварительные границы')
    dist.set(xlabel='Толщина, мкм',ylabel='Плотность, 1/мкм',title='Отдельные распределения по снимкам (локальные точки зависимы)')
    if usable:dist.legend()
    ax.grid(alpha=.2);dist.grid(alpha=.2)
    return fig
