"""Интеграционный отчёт и снимки нового UI; прежние results не перезаписываются.

Запускать из корня: python tests/validate_batch_update.py --output НОВАЯ_ПАПКА.
Номинал 50 мкм взят из задания; это не ручное подтверждение границ/концов.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from PySide6.QtGui import QFont,QFontDatabase
from PySide6.QtWidgets import QApplication
from matplotlib import get_data_path

from app_settings import ApplicationSettings
from batch_analysis import analyze_batch,comparison_record
from batch_ui import BatchDialog
from image_processing import sha256
from workflow import write_json


def settle(app: QApplication) -> None:
    """Дать Qt выполнить отложенные resize/draw без удержания рабочего GIL."""
    for _ in range(8):
        app.processEvents();time.sleep(.03)


def validate(output: str|Path) -> dict[str,Any]:
    """Повторно рассчитать доступные TIFF в новой папке и проверить сохранность."""
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=True)
    names=['R-2.tif','R-1.tif','L-2.tif','U-1_LQ.tif','D-0(1).tif']
    paths=[str((ROOT/name).resolve()) for name in names if (ROOT/name).exists()]
    before={path:sha256(path) for path in paths}
    items=analyze_batch(paths,out/'batch',lengths_um={p:10. if Path(p).name=='R-2.tif' else 50. for p in paths},
                        confirmed_nominals=set(paths))
    records=[comparison_record(item) for item in items]
    assert all(not item.project.boundaries_reviewed and not item.project.calibration.confirmed
               for item in items if item.project and item.project.calibration)
    assert all(sha256(path)==digest for path,digest in before.items())
    app=QApplication.instance() or QApplication([])
    font_id=QFontDatabase.addApplicationFont(str(Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'))
    families=QFontDatabase.applicationFontFamilies(font_id)
    if families:app.setFont(QFont(families[0],9))
    settings=ApplicationSettings(out/'validation_preferences.ini')
    dialog=BatchDialog(settings=settings);dialog.items=items;dialog.output.setText(str(out/'batch'))
    dialog.graph_tabs.setCurrentIndex(0)
    dialog.refresh_table();dialog.resize(1700,1100);dialog.splitter.setSizes([300,650]);dialog.show()
    dialog.table.selectRow(0);dialog.update_plot();settle(app)
    dialog.grab().save(str(out/'batch_comparison.png'))
    graph_sizes=[dialog.comparison_panel.canvas.height()]
    dialog.graph_tabs.setCurrentIndex(1);dialog.histogram_mode.setCurrentIndex(1);settle(app)
    dialog.grab().save(str(out/'batch_distributions.png'))
    graph_sizes.append(dialog.distribution_panel.canvas.height())
    dialog.graph_tabs.setCurrentIndex(2);settle(app)
    dialog.grab().save(str(out/'batch_individual.png'))
    graph_sizes.append(dialog.image_panel.canvas.height())
    dialog.close();settle(app)
    historical=ROOT/'results/ui_update_validation/existing_results_before.json'
    preserved=[];changed=[]
    if historical.exists():
        hashes=json.loads(historical.read_text(encoding='utf-8'))
        for path,digest in hashes.items():
            (preserved if (ROOT/path).is_file() and sha256(ROOT/path)==digest else changed).append(path)
    assert not changed,f'Изменились прежние результаты: {changed}'
    report={'reason':'Проверка новой автопроверки и UI; исходный алгоритм сегментации и геометрии сохранён.',
            'nominal_source':'50 мкм — значение из задания пользователя; подтверждён только номинал для проверки автоцепочки.',
            'manual_boundaries_confirmed':False,'source_hashes_before_after':before,
            'missing_sources':[name for name in names if not (ROOT/name).exists()],
            'records':records,'canvas_heights_px':graph_sizes,'historical_results_unchanged':len(preserved),
            'historical_results_changed':changed}
    write_json(out/'validation_report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    report=validate(parser.parse_args().output)
    print(json.dumps({'files':len(report['records']),'missing':report['missing_sources'],
                      'states':{r['file']:r['review_state'] for r in report['records']},
                      'unchanged_historical_files':report['historical_results_unchanged'],
                      'canvas_heights_px':report['canvas_heights_px']},ensure_ascii=False,indent=2))
