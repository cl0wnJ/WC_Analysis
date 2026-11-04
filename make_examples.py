"""Воспроизводимые ПРЕДВАРИТЕЛЬНЫЕ примеры на настоящем R-2.tif.

Ориентир нарисован разработчиком приблизительно по исходному изображению;
это не эталонная металлографическая разметка и не результат оператора.
"""
import json
from pathlib import Path
from workflow import Project,export_results,write_json
from image_processing import sha256
from statistics import summarize


def main() -> None:
    """Явно пересчитать исторические примеры R-2 с записанным ориентиром.

    Скрипт перезаписывает собственные папки examples; для обычного запуска
    и тестов он не нужен. Не вызывать для уже принятых результатов без причины.
    """
    root=Path(__file__).resolve().parent
    source=root/'R-2.tif';before=sha256(source)
    automatic=Project.open(source);automatic.analyze()
    export_results(automatic,root/'results/automatic')
    p=Project.open(source,length_um=10)
    p.anchors=json.loads((root/'example_guide.json').read_text(encoding='utf-8'))
    # Открытая к поверхности пора около y=760 даёт веер минимумов. Она
    # отмечена явно как дефект для примера ручного исключения, а не сглажена.
    p.rectangles=[[1000,744,1044,779]]
    # Номинал 10 мкм и положение линейки визуально прочитаны на оригинале.
    # Границы при этом НЕ подтверждены.
    if p.calibration:
        p.calibration.confirmed=True
        p.calibration.source='auto_candidate_visually_checked_for_demo'
    p.analyze()
    p.diagnostics['example_note']='Приблизительный визуальный ориентир разработчика; границы не аттестованы. Исключена открытая пора у поверхности (y=744–779).'
    export_results(p,root/'results/guided')
    summaries={'euclidean':summarize(p.values())}
    p.method='normal';p.remeasure()
    export_results(p,root/'results/normal')
    summaries['normal']=summarize(p.values())
    summaries['note']='Черновые значения, зависят от предложенного ориентира; не экспериментальная аттестация. Схемы выборки методов различаются.'
    write_json(root/'results/method_comparison.json',summaries)
    assert sha256(source)==before,'Исходный файл изменился'
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
