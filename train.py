"""Fine-tune YOLOv8n (COCO-pretrained) on the VisDrone subset."""
from ultralytics import YOLO

SEED = 42
model = YOLO("yolov8n.pt")          # same architecture as the baseline
model.train(
    data="data/visdrone.yaml",
    epochs=10,
    batch=16,
    imgsz=640,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=1,
    close_mosaic=2,
    patience=100,
    device="cpu",
    workers=2,
    seed=SEED,
    deterministic=True,
    project="runs",
    name="finetune",
    exist_ok=True,
    plots=True,
)

# Ultralytics nests the output folder; copy it to a fixed, simple location.
import shutil
shutil.copytree(model.trainer.save_dir, "runs/finetune", dirs_exist_ok=True)
