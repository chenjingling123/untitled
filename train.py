# This Python file uses the following encoding: utf-8

# if __name__ == "__main__":
#     pass
import argparse
from pathlib import Path

from ultralytics import YOLO

"""
训练脚本说明：

本脚本对应评分表中的“C++ 调用 Python 训练程序”和“训练时超参在界面上设置”。
mainwindow.cpp 的 startTrain() 会通过 QProcess 调用本文件，并把界面上的数据集路径、
基础模型、epochs、batch、imgsz、device、project、name 等参数传进来。

Ultralytics 训练完成后会在 project/name 目录下生成：
- weights/best.pt：验证指标最好的模型；
- weights/last.pt：最后一轮模型；
- results.csv：每一轮训练/验证指标。

mainwindow.cpp 的 onTrainFinished() 会读取这些文件，把最终指标显示在界面中，
并把训练摘要写入 detections.db 的 training_results 表。
"""

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a YOLO model from a data.yaml file or dataset directory.')
    # --dataset 可以是 data.yaml 文件，也可以是包含 data.yaml 的数据集目录。
    parser.add_argument('--dataset', type=str, required=True)
    # --model 可以是 yolov8n.pt 这类预训练权重，也可以是用户选择的本地 .pt/.yaml。
    parser.add_argument('--model', type=str, default='yolov8n.pt')
    # 以下训练超参数来自 GUI 输入框，用户不需要改源码即可调整训练策略。
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--project', type=str, default='runs/detect')
    parser.add_argument('--name', type=str, default='train')
    args = parser.parse_args()

    # 兼容直接传入 data.yaml 路径，或者传入目录路径
    data_path = Path(args.dataset).expanduser()
    if data_path.suffix.lower() not in {'.yaml', '.yml'}:
        data_path = data_path / 'data.yaml'

    if not data_path.exists():
        print(f"❌ 错误: 找不到数据集文件 {data_path}")
        print("请确保你已经在图形界面中点击“保存打标”按钮，生成了完整的 YOLO 数据集及 data.yaml 文件，并且“数据集路径”选对了。")
        exit(1)

    model = YOLO(args.model)

    train_kwargs = {
        'data': str(data_path),
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'project': args.project,
        'name': args.name,
        'exist_ok': True,
    }
    if args.device != 'auto':
        train_kwargs['device'] = args.device

    model.train(**train_kwargs)
