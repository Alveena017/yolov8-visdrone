"""Run baseline and fine-tuned YOLOv8n on the SAME test images and cache the raw predictions.

Usage: python predict_test.py [path/to/best.pt]

1) accuracy pass : conf=0.001, iou=0.7, multi-label NMS (same as model.val()), all test images -> results/preds_*.pkl
2) timing pass   : conf=0.25, batch size 1, 200 random test images, after warm-up -> results/timing.json
Both models use imgsz=640 and run on CPU.
"""
import json, pickle, random, sys
from pathlib import Path
import numpy as np
import cv2, torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms, ops

IMGSZ, SEED = 640, 42
BEST = sys.argv[1] if len(sys.argv) > 1 else "runs/finetune/weights/best.pt"
COCO2VIS = {0: 0, 1: 2, 2: 3, 3: 9, 5: 8, 7: 5}   # person, bicycle, car, motorcycle, bus, truck
MODELS = {"baseline": ("yolov8n.pt", COCO2VIS), "finetuned": (BEST, None)}
files = sorted(Path("data/test/images").glob("*.jpg"))
Path("results").mkdir(exist_ok=True)

timing = {}
for tag, (w, mapping) in MODELS.items():
    model = YOLO(w)
    out = {}
    # Same procedure as Ultralytics' validator: letterbox -> network -> multi-label NMS (conf 0.001, IoU 0.7)
    net = model.model.eval().float()
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        lb = LetterBox((IMGSZ, IMGSZ), auto=True, stride=32)(image=img)
        x = torch.from_numpy(np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))).float()[None] / 255
        with torch.no_grad():
            pred = net(x)
        det = nms.non_max_suppression(pred, 0.001, 0.7, multi_label=True, max_det=300)[0]
        det[:, :4] = ops.scale_boxes(x.shape[2:], det[:, :4], img.shape)
        xyxy, conf, cls = det[:, :4].numpy(), det[:, 4].numpy(), det[:, 5].numpy().astype(int)
        if mapping is not None:                      # COCO class -> VisDrone class, drop the rest
            keep = np.isin(cls, list(mapping))
            xyxy, conf, cls = xyxy[keep], conf[keep], np.array([mapping[c] for c in cls[keep]], dtype=int)
        out[f.stem] = dict(xyxy=xyxy, conf=conf, cls=cls, shape=img.shape[:2])
        if i % 400 == 0:
            print(tag, i, "/", len(files), flush=True)
    pickle.dump(out, open(f"results/preds_{tag}.pkl", "wb"))

    # timing pass (fresh model object, warm-up first)
    model = YOLO(w)
    sample = random.Random(SEED).sample(files, 200)
    for f in sample[:5]:
        model.predict(str(f), imgsz=IMGSZ, conf=0.25, device="cpu", verbose=False)
    pre, inf, post = [], [], []
    for f in sample:
        r = model.predict(str(f), imgsz=IMGSZ, conf=0.25, iou=0.7, device="cpu", verbose=False)[0]
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    tot = np.array(pre) + np.array(inf) + np.array(post)
    timing[tag] = dict(preprocess_ms=float(np.mean(pre)), inference_ms=float(np.mean(inf)),
                       postprocess_ms=float(np.mean(post)), total_ms=float(tot.mean()),
                       fps=float(1000 / tot.mean()), n_images=len(sample))
    print(tag, timing[tag], flush=True)
json.dump(timing, open("results/timing.json", "w"), indent=2)
