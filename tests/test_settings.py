"""Сохранение QSettings между процессами и независимые длины новых линеек."""
import copy
import json
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from app_settings import ApplicationSettings
from quality_control import ValidationConfig
from workflow import Project
from test_quality_control import automatic_project


def test_preferences_survive_process_restart(tmp_path):
    settings=ApplicationSettings(tmp_path/'prefs.ini')
    settings.set_value('calibration/default_um',50.)
    settings.set_value('files/last_folder',str(tmp_path))
    settings.set_value('plots/bins',29)
    settings.save_validation(ValidationConfig(relative_jump_limit=.35))
    settings.sync()
    code=("import json,sys;from app_settings import ApplicationSettings;"
          "s=ApplicationSettings(sys.argv[1]);print(json.dumps([s.default_scale_um,"
          "s.last_folder,s.value('plots/bins'),s.validation.relative_jump_limit]))")
    result=subprocess.run([sys.executable,'-c',code,str(tmp_path/'prefs.ini')],
                          capture_output=True,text=True,check=True)
    values=json.loads(result.stdout)
    assert values[0]==50 and values[1]==str(tmp_path)
    assert int(values[2])==29 and values[3]==.35


def test_two_automatically_detected_lengths_have_independent_k(tmp_path):
    p=automatic_project(tmp_path)
    raw=tifffile.imread(p.image_path)
    raw[510:515,200:401]=255
    other=tmp_path/'different_magnification.tif';tifffile.imwrite(other,raw)
    q=Project.open(other,length_um=50)
    assert q.calibration.length_px==200 and p.calibration.length_px==100
    q.calibration.nominal_confirmed=True;q.bottom=480
    q.surface=p.surface.copy();q.inner=p.inner.copy();q.diagnostics=copy.deepcopy(p.diagnostics)
    q.remeasure()
    assert q.display_k==.25 and p.display_k==.5
    assert q.values(preview=True).mean()==pytest.approx(p.values(preview=True).mean()/2)
    assert not q.calibration.confirmed and not p.calibration.confirmed
