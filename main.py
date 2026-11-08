"""Запуск приложения WC Analysis или пакетного предварительного анализа."""
import argparse
import json
from pathlib import Path
import sys


def main() -> int:
    """Запустить Qt или воспроизводимый одиночный/пакетный расчёт из CLI."""
    parser=argparse.ArgumentParser(description="Измерение толщины слоя WC по SEM")
    parser.add_argument('--analyze',metavar='IMAGE',help='анализ без интерфейса')
    parser.add_argument('--output')
    parser.add_argument('--orientation',choices=['AUTO','LEFT','RIGHT','TOP','BOTTOM'],default='AUTO')
    parser.add_argument('--scale-length',type=float,help='номинал линейки в мкм; её длина в px измеряется для каждого кадра отдельно')
    parser.add_argument('--batch',nargs='*',metavar='TIFF',help='пакет TIFF-файлов')
    parser.add_argument('--batch-folder',help='папка TIFF для пакетного анализа')
    parser.add_argument('--guide',help='JSON-массив ориентиров [[x,y],...] для G')
    parser.add_argument('--confirm-scale',action='store_true',help='подтвердить предварительно проверенную линейку и явно указанный номинал')
    parser.add_argument('--confirm-scale-nominal',action='store_true',help='подтвердить только физические номиналы новых пакетных линеек; границы остаются автоматическими')
    parser.add_argument('--step',type=float,default=20.)
    parser.add_argument('--method',choices=['euclidean','normal'],default='euclidean')
    parser.add_argument('--bottom',type=int)
    parser.add_argument('--normal-window',type=float,default=15.)
    parser.add_argument('--sensitivity',type=float,default=1.)
    parser.add_argument('--segmentation',choices=['texture','neural'],default=None,help='метод выделения G; по умолчанию прежний текстурный')
    parser.add_argument('--model',help='модель *.wcmodel.npz для нейросетевого режима')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    args=parser.parse_args()
    if args.scale_length is not None:
        import math
        if not math.isfinite(args.scale_length) or args.scale_length<=0:parser.error('Номинал линейки должен быть положительным.')
    if args.batch is not None or args.batch_folder:
        if args.analyze:parser.error('Выберите одиночный или пакетный анализ.')
        if args.confirm_scale:parser.error('Проверьте и подтвердите масштаб каждого снимка в редакторе; пакетное подтверждение не выполняется.')
        from batch_analysis import collect_images,analyze_batch,comparison_record
        paths=collect_images(args.batch or [],args.batch_folder)
        if not paths:parser.error('В пакете нет TIFF-файлов.')
        try:
            items=analyze_batch(paths,args.output or 'results/batch',
                                {p:args.scale_length for p in paths} if args.scale_length is not None else {},args.orientation,
                                confirmed_nominals=set(paths) if args.confirm_scale_nominal else set(),
                                segmentation_backend=args.segmentation,model_path=args.model,neural_device=args.device)
            print(json.dumps([comparison_record(i) for i in items],ensure_ascii=False,indent=2))
            return 1 if any(i.error for i in items) else 0
        except (ValueError,OSError,RuntimeError) as exc:
            print(f'Ошибка пакетного анализа: {exc}',file=sys.stderr);return 1
    if args.analyze:
        from workflow import Project,export_results
        try:
            p=Project.open(args.analyze,length_um=args.scale_length);p.orientation=args.orientation
            p.segmentation_backend=args.segmentation or 'texture';p.model_path=args.model;p.neural_device=args.device
            p.step=args.step;p.method=args.method;p.normal_window=args.normal_window
            p.sensitivity=args.sensitivity
            if args.bottom is not None:p.bottom=args.bottom
            if args.guide:p.anchors=json.loads(Path(args.guide).read_text(encoding='utf-8'))
            if args.confirm_scale:
                if p.calibration is None:raise ValueError("Линейка не найдена: масштаб нельзя подтвердить.")
                if p.calibration.length_um is None:raise ValueError('Укажите проверенный номинал через --scale-length.')
                p.calibration.confirmed=True
            p.analyze()
            target=export_results(p,args.output or 'results/automatic')
            print(f"{p.status}\nN={len(p.rows)}; единицы: {'мкм' if p.k is not None else 'px'}\n{target.resolve()}")
            return 0
        except (ValueError,OSError,RuntimeError) as exc:
            print(f"Ошибка анализа: {exc}",file=sys.stderr)
            return 1
    from PySide6.QtWidgets import QApplication
    from gui import MainWindow
    app=QApplication(sys.argv[:1])
    app.setApplicationName('WC — толщина слоя')
    window=MainWindow();window.show()
    return app.exec()


if __name__=='__main__':
    raise SystemExit(main())
