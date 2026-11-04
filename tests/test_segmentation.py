import numpy as np
import pytest
from image_processing import load_image, detect_scale_bar,Calibration,analysis_mask
from segmentation import segment
from synthetic_validation import synthetic_image


@pytest.mark.parametrize('kind',['parallel','inclined','curved','rough'])
def test_known_texture_transition(kind):
    image,s,g=synthetic_image(kind,pores=True)
    result=segment(image,bottom=image.shape[0])
    assert np.median(abs(result.surface[40:-40,0]-s[40:-40,0]))<2
    assert np.median(abs(result.inner[40:-40,0]-g[40:-40,0]))<9
    assert (result.inner[:,0]<result.surface[:,0]).all()
    assert result.warnings


def test_guided_corridor():
    image,s,g=synthetic_image('rough')
    anchors=g[::60].tolist()
    result=segment(image,bottom=480,anchors=anchors,sensitivity=2)
    prior=np.interp(result.inner[:,1],np.array(anchors)[:,1],np.array(anchors)[:,0])
    assert np.max(abs(result.inner[:,0]-prior))<32


def test_scale_missing_does_not_invent():
    cal,_=detect_scale_bar(np.zeros((128,256),np.float32))
    assert cal is None
    with pytest.raises(ValueError):
        _=Calibration([[1,1],[1,1]]).um_per_px


def test_manual_scale_and_mask():
    assert Calibration([[10,10],[70,90]],10).um_per_px==pytest.approx(.1)
    valid=analysis_mask((100,100),80,[[10,20,30,40]])
    assert not valid[30,20] and not valid[90,50] and valid[10,50]


def test_tiff_uint16_preserves_original_grid_and_values(tmp_path):
    import tifffile
    data=np.linspace(0,65535,128*256).reshape(128,256).astype('uint16')
    path=tmp_path/'raw.tif';tifffile.imwrite(path,data)
    raw,gray=load_image(path)
    assert raw.dtype==np.uint16 and np.array_equal(raw,data)
    assert gray.shape==data.shape and gray.dtype==np.float32
    assert gray.min()>=0 and gray.max()<=1


def test_multipage_tiff_rejected(tmp_path):
    import tifffile
    path=tmp_path/'stack.tif'
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((64,64),'uint8'))
        writer.write(np.ones((64,64),'uint8'))
    with pytest.raises(ValueError,match='Многостраничный'):load_image(path)
