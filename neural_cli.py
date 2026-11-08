"""Подготовка разметок и обучение дополнительного нейросетевого режима WC."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    """Запустить импорт пары, добавление проекта, обучение или диагностику GPU."""
    parser=argparse.ArgumentParser(description='WC: обучение одноканальной U-Net')
    sub=parser.add_subparsers(dest='action',required=True)
    imported=sub.add_parser('import-red',help='красная линия с размеченной копии')
    imported.add_argument('--image',required=True);imported.add_argument('--marked',required=True)
    imported.add_argument('--dataset',required=True);imported.add_argument('--scale-length',type=float)
    imported.add_argument('--group',default='');imported.add_argument('--project-output')
    reviewed=sub.add_parser('add-project',help='разметка проверенного проекта')
    reviewed.add_argument('--project',required=True);reviewed.add_argument('--dataset',required=True)
    reviewed.add_argument('--group',default='')
    trained=sub.add_parser('train',help='обучить сеть по manifest.json')
    trained.add_argument('--dataset',required=True);trained.add_argument('--output',required=True)
    trained.add_argument('--epochs',type=int,default=30);trained.add_argument('--steps',type=int,default=24)
    trained.add_argument('--patch',type=int,default=256);trained.add_argument('--batch-size',type=int,default=2)
    trained.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    trained.add_argument('--seed',type=int,default=42)
    trained.add_argument('--train-all',action='store_true',help='обучить на всех разметках без независимой проверки (эксперимент)')
    trained.add_argument('--initial-model',help='продолжить обучение модели; старый файл не изменяется')
    sub.add_parser('hardware',help='фактические CUDA/GPU/VRAM')
    args=parser.parse_args()
    try:
        if args.action=='import-red':
            from neural_data import import_red_annotation
            p=import_red_annotation(args.image,args.marked,args.dataset,length_um=args.scale_length,group_id=args.group)
            if args.project_output:p.save(args.project_output)
            print(f'Разметка добавлена; точек G: {len(p.inner)}; измерительный проект не подтверждён.')
        elif args.action=='add-project':
            from workflow import Project
            from neural_data import save_sample
            print(save_sample(Project.restore(args.project),args.dataset,group_id=args.group))
        elif args.action=='train':
            from neural_model import train_model
            def progress(entry: dict) -> None:
                """Показывать loss отдельно от независимой validation Dice."""
                print(json.dumps(entry,ensure_ascii=False),flush=True)
            print(train_model(args.dataset,args.output,epochs=args.epochs,steps_per_epoch=args.steps,
                              patch=args.patch,batch_size=args.batch_size,device=args.device,seed=args.seed,callback=progress,
                              validation_fraction=0 if args.train_all else .2,initial_model=args.initial_model))
        else:
            from neural_model import hardware_info
            print(json.dumps(hardware_info(),ensure_ascii=False,indent=2))
        return 0
    except (ValueError,OSError,RuntimeError,InterruptedError) as exc:
        print(f'Ошибка: {exc}');return 1


if __name__=='__main__':raise SystemExit(main())
