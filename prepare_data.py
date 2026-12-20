"""Convert VisDrone-DET to YOLO format and build seeded subsets.

Usage: python prepare_data.py --raw ../raw --out data --n_train 1000 --n_val 200 --seed 42
Images are resized so the longer side is at most 640 px (same size YOLOv8 would use
at imgsz=640), which only speeds up data loading. Labels are normalised, so they
do not change.
"""
import argparse, random, shutil
from pathlib import Path
import cv2

NAMES = ["pedestrian", "people", "bicycle", "car", "van",
         "truck", "tricycle", "awning-tricycle", "bus", "motor"]
MAXSIDE = 640


def convert_split(raw_dir, out_dir, n, seed):
    imgs = sorted((raw_dir / "images").glob("*.jpg"))
    if n and n < len(imgs):
        imgs = sorted(random.Random(seed).sample(imgs, n))
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    total_boxes = 0
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        s = MAXSIDE / max(h, w)
        if s < 1:
            im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / "images" / p.name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for row in (raw_dir / "annotations" / (p.stem + ".txt")).read_text().strip().splitlines():
            x, y, bw, bh, score, cat = [int(v) for v in row.split(",")[:6]]
            if score == 0 or cat == 0 or cat > 10 or bw <= 0 or bh <= 0:
                continue  # ignored regions / "others"
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            lines.append(f"{cat-1} {cx:.6f} {cy:.6f} {bw/w:.6f} {bh/h:.6f}")
        total_boxes += len(lines)
        (out_dir / "labels" / (p.stem + ".txt")).write_text("\n".join(lines))
    return len(imgs), total_boxes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="../raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=0, help="0 = use all test-dev images")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    raw, out = Path(a.raw).resolve(), Path(a.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    for split, src, n in [("train", "VisDrone2019-DET-train", a.n_train),
                          ("val", "VisDrone2019-DET-val", a.n_val),
                          ("test", "VisDrone2019-DET-test-dev", a.n_test)]:
        ni, nb = convert_split(raw / src, out / split, n, a.seed)
        print(f"{split}: {ni} images, {nb} boxes")
    yaml = (f"path: {out}\ntrain: train/images\nval: val/images\ntest: test/images\n"
            f"nc: 10\nnames: {NAMES}\n")
    (out / "visdrone.yaml").write_text(yaml)
    print("wrote", out / "visdrone.yaml")
