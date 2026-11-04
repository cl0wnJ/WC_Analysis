import numpy as np
import pytest
from measurements import measure,project_points,resample_polyline


@pytest.mark.parametrize('method',['euclidean','normal'])
def test_parallel_and_subpixel_projection(method):
    s=np.array([[100.,0.],[100.,500.]])
    g=np.array([[60.,20.],[60.,480.]])
    rows=measure(s,g,17,method)
    assert len(rows)>20
    assert all(r['distance_px']==pytest.approx(40) for r in rows)
    assert all(r['q_x']==100 and r['p_x']==60 for r in rows)
    q,d,arc,end=project_points([[60,123.456]],s)
    assert q[0]==pytest.approx([100,123.456])
    assert not end[0]


@pytest.mark.parametrize('method',['euclidean','normal'])
def test_inclined_is_not_horizontal(method):
    y=np.arange(-200.,700.)
    s=np.column_stack((300+.5*y,y));g=np.column_stack((200+.5*y,y))
    rows=measure(s,g,20,method)
    rows=[r for r in rows if 0<r['p_y']<500 and not r['endpoint']]
    assert max(abs(r['distance_px']-100/np.sqrt(1.25)) for r in rows)<1e-8
    assert all(abs(r['p_y']-r['q_y'])>1 for r in rows)


def test_circular_arcs():
    t=np.linspace(-1.1,1.1,1601)
    s=np.column_stack((200+180*np.cos(t),250+180*np.sin(t)))
    g=np.column_stack((200+140*np.cos(t),250+140*np.sin(t)))
    for method in ('euclidean','normal'):
        rows=[r for r in measure(s,g,4,method,normal_window=8) if 140<r['p_y']<360]
        assert len(rows)>20
        assert max(abs(r['distance_px']-40) for r in rows)<.02


def test_rough_inner_and_measurement_endpoints_match():
    y=np.arange(0.,500.)
    s=np.column_stack((np.full_like(y,300),y))
    g=np.column_stack((200+15*np.sin(y/20),y))
    for r in measure(s,g,11):
        assert r['distance_px']==pytest.approx(300-r['p_x'])
        assert np.hypot(r['p_x']-r['q_x'],r['p_y']-r['q_y'])==pytest.approx(r['distance_px'])


def test_mask_filters_entire_segment():
    mask=np.zeros((200,200),bool);mask[50:80,85]=True
    rows=measure([[100,0],[100,199]],[[60,0],[60,199]],10,exclusion_mask=mask)
    assert not any(50<=r['p_y']<80 for r in rows)
    assert any(r['p_y']==90 for r in rows)


def test_normal_has_no_extrapolation_and_intersections_fail():
    rows=measure([[100,0],[100,200]],[[60,50],[60,150]],10,'normal')
    assert all(50<=r['q_y']<=150 for r in rows)
    with pytest.raises(ValueError):measure([[0,0],[100,100]],[[0,100],[100,0]])
    with pytest.raises(ValueError):measure([[1,0],[1,100]],[[0,0],[0,100]],0)
    with pytest.raises(ValueError):resample_polyline([[1,1],[1,1]],10)


def test_folded_inner_first_normal_intersection_differs_from_nearest_sampling():
    s=[[100,0],[100,100]]
    g=[[30,10],[30,90],[70,90],[70,10]]
    normal=measure(s,g,10,'normal')
    assert normal and all(r['distance_px']==pytest.approx(30) for r in normal)
    shortest=measure(s,g,10,'euclidean')
    assert max(r['distance_px'] for r in shortest)==pytest.approx(70)


def test_distance_to_finite_surface_flags_endpoint():
    rows=measure([[100,20],[100,80]],[[60,0],[60,100]],10)
    assert rows[0]['endpoint']
    assert rows[0]['distance_px']==pytest.approx(np.hypot(40,20))
    assert not next(r for r in rows if r['p_y']==50)['endpoint']
