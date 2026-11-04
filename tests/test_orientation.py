import numpy as np
import pytest
from orientation import Frame,detect_orientation,edit_contour,validate_layer
from segmentation import segment
from segmentation import detect_surface
from measurements import measure
from synthetic_validation import synthetic_image


@pytest.mark.parametrize('side',['RIGHT','LEFT','TOP','BOTTOM'])
def test_pixel_centers_and_subpixel_roundtrip(side):
    img=np.arange(35).reshape(5,7);f=Frame(img.shape,side)
    xy=np.array([[0,0],[6,4],[2,3],[1.25,2.7]])
    assert np.allclose(f.to_original(f.to_canonical(xy)),xy)
    for x,y in xy[:3].astype(int):
        u,v=f.to_canonical([[x,y]])[0].astype(int)
        assert f.image(img)[v,u]==img[y,x]


@pytest.mark.parametrize('turns,side',[(0,'RIGHT'),(1,'TOP'),(2,'LEFT'),(3,'BOTTOM')])
def test_auto_segmentation_and_physical_rotation_invariance(turns,side):
    image,s,g=synthetic_image('curved',pores=True)
    rotated=np.rot90(image,turns).copy();h,w=rotated.shape
    detected=detect_orientation(rotated,h)
    assert detected.side==side
    original=segment(image,bottom=len(image))
    result=segment(rotated,bottom=h,orientation='AUTO')
    frame=Frame(rotated.shape,side)
    assert np.allclose(frame.to_canonical(result.surface),original.surface)
    assert np.allclose(frame.to_canonical(result.inner),original.inner)
    for method in ('euclidean','normal'):
        before=measure(original.surface,original.inner,13,method)
        after=measure(result.surface,result.inner,13,method)
        assert len(before)==len(after)
        assert np.allclose([r['distance_px']*.25 for r in before],[r['distance_px']*.25 for r in after],atol=1e-8)
        for a,b in zip(before,after):
            assert frame.to_canonical([[b['p_x'],b['p_y']]])[0]==pytest.approx([a['p_x'],a['p_y']])
            assert frame.to_canonical([[b['q_x'],b['q_y']]])[0]==pytest.approx([a['q_x'],a['q_y']])


def test_bottom_background_separate_from_service_footer():
    image,_,_=synthetic_image(pores=True)
    image=np.rot90(image,3).copy()
    footer=np.zeros((100,image.shape[1]),np.float32)
    footer[50:55,100:250]=1;footer[70:85,::7]=1
    combined=np.vstack((image,footer))
    assert detect_orientation(combined,bottom=len(image)).side=='BOTTOM'
    no_background=np.full_like(image,.5)
    no_background[::11,::17]=0
    assert detect_orientation(np.vstack((no_background,footer)),bottom=len(image)).side is None


def test_open_crack_is_not_external_surface():
    import cv2
    image,s,_=synthetic_image()
    cv2.line(image,(250,150),(536,220),0,4)
    detected,_=detect_surface(image,len(image))
    assert np.max(abs(detected[100:300,0]-s[100:300,0]))<3


@pytest.mark.parametrize('side',['LEFT','TOP','BOTTOM'])
def test_manual_edit_and_guidance_original_coordinates(side):
    image,s,g=synthetic_image()
    turns={'LEFT':2,'TOP':1,'BOTTOM':3}[side]
    rotated=np.rot90(image,turns).copy();f=Frame(rotated.shape,side)
    points=f.to_original([[410,40],[420,400]])
    original_g=f.to_original(g)
    edited=edit_contour(original_g,points,f)
    ec=f.to_canonical(edited)
    assert np.interp(220,ec[:,1],ec[:,0])==pytest.approx(415)
    result=segment(rotated,bottom=len(rotated),orientation=side,anchors=f.to_original(g[::80]))
    validate_layer(result.surface,result.inner,rotated.shape,side)
