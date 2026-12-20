AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model
=====================================================================

1. WHAT THIS PROJECT DOES
-------------------------
Compares the original COCO-pretrained YOLOv8n (baseline, no fine-tuning) with the same
model fine-tuned on VisDrone, on the same test images, same architecture and same image
size (640).

2. DATASET
----------
VisDrone2019-DET (10 classes: pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor). Sources: https://github.com/VisDrone/VisDrone-Dataset and
https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset . I used the Ultralytics copy of
the official files:
  https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip
  .../VisDrone2019-DET-val.zip   and   .../VisDrone2019-DET-test-dev.zip

Subset and split sizes (all experiments ran on a 2-core CPU, so a subset was used):
  Train      : 1,000 images random subset of the 6,471 train images   (54,051 boxes)
  Validation :   200 images random subset of the 548 val images       (13,492 boxes)
  Test       : 1,610 images, the full VisDrone2019-DET-test-dev set   (75,102 boxes)
The test set is never used for training or for choosing the model.

3. PREPROCESSING (prepare_data.py)
----------------------------------
- VisDrone annotations converted to YOLO format (class x_center y_center w h, normalised).
- Ignored regions (score 0) and the "others" class are removed; classes 1-10 become 0-9.
- Images resized so the longer side is at most 640 px (only speeds up loading).
- Subsets chosen with random seed 42.

4. EXECUTION ENVIRONMENT
------------------------
Linux, Python 3.13, CPU only (2 cores, 8 GB RAM, no GPU). Training time about 73 minutes.
Libraries (see requirements.txt): ultralytics 8.4.249, torch 2.16.0, torchvision 0.29.2,
opencv-python 5.0.0.93, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2.
Install:  pip install -r requirements.txt
Random seed: 42 (data subsets, training with deterministic=True, sample image selection).

5. HOW TO REPRODUCE
-------------------
1) Download the three VisDrone zip files above and unzip them into a folder called ../raw
   (so that ../raw/VisDrone2019-DET-train/images etc. exist).
2) python prepare_data.py --raw ../raw --out data --n_train 1000 --n_val 200 --seed 42
3) Download yolov8n.pt (https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)
   into this folder, then:  python train.py
   -> runs/finetune/weights/best.pt, results.csv (loss curves), args.yaml (all settings)
4) python predict_test.py runs/finetune/weights/best.pt
   Runs baseline and fine-tuned model on all test images and measures speed (CPU, batch 1).
5) python analyze.py
   Creates all tables (results/*.csv) and figures (figures/, sample_detections/).
6) Demo video:  python make_demo_input.py 0000127_00002_d_0000119 9999973_00000_d_0000129 0000074_02723_d_0000005
                python demo.py --weights best.pt --source demo_input.mp4 --seconds 18
   With a webcam:  python demo.py --weights best.pt --source 0 --seconds 18
7) python build_report.py   (rebuilds Technical_Report.docx from the saved results)
results_notebook.ipynb shows the whole analysis with all outputs kept.
Note: exact numbers can change slightly on other hardware/library versions.

6. TRAINING CONFIGURATION (full file: training_config/args.yaml)
----------------------------------------------------------------
Model YOLOv8n (yolov8n.pt start) | epochs 10 | batch 16 | imgsz 640 | optimizer AdamW |
lr0 0.001, lrf 0.01 | weight decay 0.0005 | warmup 1 epoch | close_mosaic 2 | seed 42 | device CPU

7. MAIN RESULTS (test set, 1,610 images, all 10 classes)
--------------------------------------------------------
                    Precision  Recall  mAP@0.5  mAP@0.5:0.95  Inference(ms)  FPS
Baseline             0.121     0.047   0.033    0.018          45.6          21.3
Fine-tuned           0.246     0.180   0.139    0.078          42.5          22.8
(Speed difference between the two is measurement noise; same architecture.)
Baseline class mapping: COCO person->pedestrian, bicycle->bicycle, car->car,
motorcycle->motor, bus->bus, truck->truck. COCO has no people/van/tricycle/awning-tricycle.

8. FILES
--------
Technical_Report.docx / .pdf   4-6 page report
README.txt                     this file
best.pt                        best fine-tuned weights (same as runs/finetune/weights/best.pt)
demo_video.mp4                 18 s detection demo with boxes, labels, confidence and FPS
                               (made by running demo.py on a video built from VisDrone test
                               frames; use --source 0 for a live webcam)
training_config/               args.yaml, results.csv (per-epoch losses/metrics), training log
results/                       metrics tables (csv), timing.json (cached predictions are recreated by predict_test.py)
figures/                       comparison graphs, loss curves, confidence plot, sample grid
sample_detections/             5 test images: ground truth | baseline | fine-tuned
prepare_data.py train.py predict_test.py analyze.py demo.py make_demo_input.py
build_report.py results_notebook.ipynb requirements.txt   source code
