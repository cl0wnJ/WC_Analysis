"""Проверки автоконтроля и запрета неявного ручного подтверждения."""
from pathlib import Path
import copy
import numpy as np
import pytest
import tifffile

from workflow import Project
from image_processing import Calibration
from quality_control import AUTO_PASSED,NEEDS_REVIEW,USER_CONFIRMED
from batch_analysis import BatchItem,confirm_selected_results,analyze_batch
from synthetic_validation import synthetic_image


def automatic_project(tmp_path: Path) -> Project:
    """Создать контрольный кадр с независимо измеряемой белой линейкой."""
    image,_,_=synthetic_image()
    footer=np.zeros((80,image.shape[1]),np.float32)
    footer[30:35,200:301]=1
    path=tmp_path/'sample.tif'
    tifffile.imwrite(path,np.rint(np.vstack([image,footer])*255).astype('uint8'))
    p=Project.open(path,length_um=50)
    p.bottom=480
    assert p.calibration is not None
    p.calibration.nominal_confirmed=True
    p.analyze()
    return p


def test_auto_pass_never_claims_user_confirmation(tmp_path):
    p=automatic_project(tmp_path)
    assert p.review_state==AUTO_PASSED,p.quality_report.warnings
    assert p.display_k==.5 and p.k is None
    assert not p.boundaries_reviewed and not p.calibration.confirmed
    assert p.values(preview=True).mean()==pytest.approx(p.values().mean()*.5)
    assert len(p.quality_report.checks)>=8
    assert any(c.key=='rotation' and c.passed for c in p.quality_report.checks)
    p.save(tmp_path/'project.json');loaded=Project.restore(tmp_path/'project.json')
    assert loaded.review_state==AUTO_PASSED
    assert not loaded.boundaries_reviewed and not loaded.calibration.confirmed


def test_unknown_scale_no_invented_coefficient(tmp_path):
    p=automatic_project(tmp_path)
    p.calibration.nominal_confirmed=False;p.check_quality()
    assert p.review_state==NEEDS_REVIEW and p.display_k is None
    p.calibration=None;p.check_quality()
    assert p.display_k is None
    assert any(c.key=='calibration' and not c.passed for c in p.quality_report.checks)


def test_stale_report_is_invalid_after_edit(tmp_path):
    p=automatic_project(tmp_path)
    p.inner[150,0]+=15
    assert not p.quality_current and p.review_state==NEEDS_REVIEW
    p.inner[150,0]=p.surface[150,0]+20
    report=p.check_quality()
    assert report.has_errors
    assert any(c.key=='geometry' and not c.passed for c in report.checks)


def test_confirmation_requires_explicit_action_and_never_fabricates_bar(tmp_path):
    p=automatic_project(tmp_path);item=BatchItem(p.image_path,p)
    with pytest.raises(ValueError):confirm_selected_results([item],{item.path})
    count,messages=confirm_selected_results([item],{item.path},user_action=True)
    assert count==1 and not messages
    assert p.review_state==USER_CONFIRMED and p.boundaries_reviewed and p.calibration.confirmed
    p.calibration=None
    count,messages=confirm_selected_results([item],{item.path},user_action=True)
    assert count==0 and messages


def test_preserve_saved_confirmed_calibration_on_batch_repeat(tmp_path):
    p=automatic_project(tmp_path)
    p.calibration.length_um=10;p.calibration.confirmed=True;p.boundaries_reviewed=True
    original_inner=p.inner.copy();old_k=p.k
    items=analyze_batch([p.image_path],tmp_path/'repeat',lengths_um={p.image_path:50},
                        existing_projects={p.image_path:p},confirmed_nominals={p.image_path})
    result=items[0].project
    assert result.calibration.length_um==10 and result.k==old_k
    assert result.calibration.confirmed and result.boundaries_reviewed
    assert np.array_equal(result.inner,original_inner)


def test_jumps_and_bad_orientation_remain_warnings(tmp_path):
    p=automatic_project(tmp_path)
    for index,row in enumerate(p.rows):
        row['distance_px']*=3 if index%2 else 1
    report=p.check_quality()
    assert any(c.key=='jumps' and not c.passed for c in report.checks)
    assert report.has_errors  # d уже не соответствует координатам P/Q.
