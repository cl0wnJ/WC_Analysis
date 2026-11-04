import numpy as np
import pytest
from statistics import summarize,fit_distributions,NormalDist,mean


def test_summary_and_stdlib_compatibility():
    s=summarize([1,2,3,4])
    assert s['N']==4 and s['mean']==2.5 and s['median']==2.5
    assert s['std']==pytest.approx(np.std([1,2,3,4],ddof=1))
    assert summarize([1])['std'] is None
    assert NormalDist().cdf(0)==.5 and mean([1,3])==2


def test_expected_frequencies_tails_df_and_dependence():
    a=np.random.default_rng(12).lognormal(2,.25,300)
    fits=fit_distributions(a)
    for f in fits:
        assert f['p_value'] is None
        assert f['edges'][0] is None and f['edges'][-1] is None
        assert min(f['expected'])>=5-1e-8
        assert sum(f['expected'])==pytest.approx(len(a))
        assert sum(f['observed'])==len(a)
        assert f['df']==len(f['expected'])-1-f['estimated_parameters']
    assert all(0<=f['p_value']<=1 for f in fit_distributions(a,True))
    assert fits[1]['parameters'][1]==0


def test_insufficient_and_constant():
    assert all(f['chi2'] is None and f['p_value'] is None for f in fit_distributions([1,2,3]))
    assert all(f['parameters'] is None for f in fit_distributions([3]*100))
    for a in ([],[1,np.nan],[0,1]):
        with pytest.raises(ValueError):summarize(a)
