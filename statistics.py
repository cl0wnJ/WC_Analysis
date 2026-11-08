"""Описательная статистика и осторожная интерпретация Пирсона.

Файл с требуемым именем затеняет stdlib statistics; публичные функции stdlib
сохранены, чтобы не ломать зависимости (например, NormalDist).
"""
from __future__ import annotations
from typing import Any
from collections.abc import Sequence
import importlib.util
from pathlib import Path
import sysconfig
_spec=importlib.util.spec_from_file_location('_wc_stdlib_statistics',Path(sysconfig.get_path('stdlib'))/'statistics.py')
_stdlib=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stdlib)
for _name in _stdlib.__all__:
    globals()[_name]=getattr(_stdlib,_name)

import warnings as _warnings
import numpy as np
from numpy.typing import ArrayLike,NDArray
from scipy import stats as _stats

MODEL_LABELS={'normal':'Нормальное','lognormal':'Логнормальное','emg':'EMG'}
SUMMARY_LABELS={'N':'Количество измерений','mean':'Средняя толщина','median':'Медианная толщина',
                'min':'Минимальная толщина','max':'Максимальная толщина','std':'Стандартное отклонение (SD)',
                'q25':'25-й процентиль','q75':'75-й процентиль'}


def distribution_parameters(fit: dict[str,Any],unit: str='px') -> list[dict[str,Any]]:
    """Именованные параметры с физическими единицами вместо списка SciPy.

    Для EMG SciPy хранит K=1/(σλ), а не λ. Для логнормального распределения
    shape=σ_ln, scale=exp(μ_ln); логарифм относится к d/(1 единица длины).
    Исходный массив parameters сохраняется для обратной совместимости.
    """
    params=fit.get('parameters')
    if params is None or not np.isfinite(params).all():return []
    rows=[]
    def add(name: str,symbol: str,value: float,units: str,description: str) -> None:
        """Одна строка модели для интерфейса, JSON и Excel."""
        rows.append({'name':name,'symbol':symbol,'value':float(value),'unit':units,'description':description})
    if fit['name']=='normal':
        mu,sigma=params;add('mu','μ',mu,unit,'Среднее нормального распределения')
        add('sigma','σ',sigma,unit,'Стандартное отклонение нормального распределения')
    elif fit['name']=='lognormal':
        sigma,loc,scale=params
        if sigma<=0 or scale<=0:return []
        add('mu_log','μ_ln',np.log(scale),'безразм.',f'Среднее ln(d / 1 {unit}) при loc=0')
        add('sigma_log','σ_ln',sigma,'безразм.',f'Стандартное отклонение ln(d / 1 {unit})')
        add('median','exp(μ_ln)',scale,unit,'Медиана толщины при фиксированном loc=0')
        if loc!=0:add('loc','loc',loc,unit,'Сдвиг логнормальной модели')
    elif fit['name']=='emg':
        k,mu,sigma=params
        if k<=0 or sigma<=0:return []
        add('mu','μ',mu,unit,'Среднее гауссовской компоненты EMG, не среднее всей EMG')
        add('sigma','σ',sigma,unit,'Стандартное отклонение гауссовской компоненты')
        add('lambda','λ',1/(k*sigma),'1/'+unit,'Скорость экспоненциальной компоненты: λ=1/(Kσ)')
        add('tau','τ',k*sigma,unit,'Среднее экспоненциальной компоненты: τ=1/λ')
    return rows


def format_distribution_parameters(fit: dict[str,Any],unit: str='px',separator: str='; ') -> str:
    """Читаемая подпись μ = …; σ = …; λ = … с единицами каждой величины."""
    rows=distribution_parameters(fit,unit)
    if not rows:return 'Параметры не определены'
    return separator.join(f"{r['symbol']} = {r['value']:.6g} {r['unit']}" for r in rows)


def _values(values: ArrayLike) -> NDArray[np.float64]:
    """Отклонить NaN, пустые выборки и нефизические неположительные толщины."""
    a=np.asarray(values,float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Нужна непустая одномерная выборка конечных значений.")
    if np.any(a<=0):raise ValueError("Толщина должна быть положительной.")
    return a


def summarize(values: ArrayLike) -> dict[str,int|float|None]:
    """Описать локальные толщины; SD с ddof=1 не равна ошибке среднего.

    Корреляция соседних точек не запрещает описательные квантили, но не
    позволяет считать N числом независимых образцов для вывода о материале.
    """
    a=_values(values)
    return dict(N=len(a),mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()),
                std=float(a.std(ddof=1)) if len(a)>1 else None,q25=float(np.percentile(a,25)),q75=float(np.percentile(a,75)))


def fit_distributions(values: ArrayLike,independent: bool=False,*,models: Sequence[str]|None=None) -> list[dict[str,Any]]:
    """MLE-подгонка и приближённый χ² с ν=K−1−p.

    Зависимые локальные измерения не дают валидного стандартного p-value.
    Квантильные интервалы адаптивны; для строгой калибровки нужен bootstrap.
    """
    a=_values(values);n=len(a);output=[]
    for name,dist,nparams in [('normal',_stats.norm,2),('lognormal',_stats.lognorm,2),('emg',_stats.exponnorm,3)]:
        if models is not None and name not in models:continue
        result=dict(name=name,parameters=None,estimated_parameters=nparams,chi2=None,df=None,p_value=None,
                    edges=[],observed=[],expected=[],warnings=[])
        notes=result['warnings']
        notes.append("χ²-аппроксимация приближённая: MLE по непрерывным данным и адаптивные интервалы; для строгого вывода нужен bootstrap.")
        if not independent:
            notes.append("Независимость не подтверждена; соседние локальные измерения зависимы. p-value не интерпретируется.")
        if len(a)<2 or np.ptp(a)<=max(1e-12,abs(a.mean())*1e-12):
            notes.append("Вырожденная или слишком короткая выборка: подгонка и критерий не определены.")
            output.append(result);continue
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter('ignore',RuntimeWarning)
                params=dist.fit(a,floc=0) if name=='lognormal' else dist.fit(a)
            if not np.isfinite(params).all() or params[-1]<=0:
                raise ValueError("Некорректные параметры распределения.")
            result['parameters']=[float(v) for v in params]
            # Полные хвосты и ожидаемая частота >=5 во всех интервалах.
            bins=min(12,n//5)
            if bins<=nparams+1:
                notes.append("Недостаточно данных: интервалы с E≥5 не дают положительного числа степеней свободы.")
                output.append(result);continue
            edges=dist.ppf(np.linspace(0,1,bins+1),*params)
            edges[0]=-np.inf;edges[-1]=np.inf
            if not np.all(np.diff(edges)>0):raise ValueError("Совпадающие границы интервалов.")
            observed,_=np.histogram(a,bins=edges)
            expected=n*np.diff(dist.cdf(edges,*params))
            if np.any(expected<5-1e-8) or abs(expected.sum()-n)>1e-6:
                notes.append("Ожидаемые частоты не удовлетворяют условиям критерия.")
                output.append(result);continue
            df=bins-1-nparams
            chi2=float(np.sum((observed-expected)**2/expected))
            result.update(chi2=chi2,df=df,
                          p_value=float(_stats.chi2.sf(chi2,df)) if independent else None,
                          edges=[float(x) if np.isfinite(x) else None for x in edges],
                          observed=observed.tolist(),expected=expected.tolist())
            if np.any(observed<5):
                notes.append("Есть наблюдаемые частоты <5; χ²-приближение может быть неточным.")
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            notes.append(f"Подгонка не выполнена: {exc}")
        output.append(result)
    return output
