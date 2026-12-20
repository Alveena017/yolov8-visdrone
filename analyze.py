"""Compute all metrics, tables and figures from the cached predictions (see predict_test.py)."""
import json, pickle, random
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics.utils.metrics import ap_per_class, box_iou

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
SHARED = [0, 2, 3, 5, 8, 9]            # VisDrone classes that have a COCO counterpart
SEED, CONF = 42, 0.25
R = Path("results"); R.mkdir(exist_ok=True)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {"baseline": "#8c8c8c", "finetuned": "#1f6fb4"}
LAB = {"baseline": "Baseline (pretrained)", "finetuned": "Fine-tuned"}

preds = {t: pickle.load(open(R / f"preds_{t}.pkl", "rb")) for t in COL}
stems = sorted(preds["baseline"])
assert stems == sorted(preds["finetuned"])


def load_gt(stem):
    h, w = preds["baseline"][stem]["shape"]
    f = Path("data/test/labels") / f"{stem}.txt"
    a = np.loadtxt(f, ndmin=2) if f.stat().st_size else np.zeros((0, 5))
    cls = a[:, 0].astype(int)
    xyxy = np.stack([(a[:, 1] - a[:, 3] / 2) * w, (a[:, 2] - a[:, 4] / 2) * h,
                     (a[:, 1] + a[:, 3] / 2) * w, (a[:, 2] + a[:, 4] / 2) * h], 1) if len(a) else np.zeros((0, 4))
    return cls, xyxy

GT = {s: load_gt(s) for s in stems}


def match(gcls, gbox, p):
    """Ultralytics-style matching. Returns correct[npred,10] and gt_hit@0.5 [ngt]."""
    pb, pc = p["xyxy"], p["cls"]
    correct = np.zeros((len(pb), 10), bool)
    hit = np.zeros(len(gcls), bool)
    if len(gcls) == 0 or len(pb) == 0:
        return correct, hit
    iou = box_iou(torch.tensor(gbox, dtype=torch.float32), torch.tensor(pb, dtype=torch.float32)).numpy()
    iou = iou * (gcls[:, None] == pc[None, :])
    for i, t in enumerate(np.linspace(0.5, 0.95, 10)):
        x = np.array(np.nonzero(iou >= t)).T
        if len(x):
            m = np.concatenate([x, iou[x[:, 0], x[:, 1]][:, None]], 1)
            if len(x) > 1:
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
            if i == 0:
                hit[m[:, 0].astype(int)] = True
    return correct, hit


def restrict(gcls, gbox, p, classes):
    if classes is None:
        return gcls, gbox, p
    gk = np.isin(gcls, classes); pk = np.isin(p["cls"], classes)
    return gcls[gk], gbox[gk], {k: (v[pk] if k != "shape" else v) for k, v in p.items()}


def evaluate(tag, img_list=None, classes=None):
    """mAP etc. over a list of images (all test images by default)."""
    tp, cf, pc, tc = [], [], [], []
    for s in (img_list or stems):
        g, gb, p = restrict(*GT[s], preds[tag][s], classes)
        c, _ = match(g, gb, p)
        tp.append(c); cf.append(p["conf"]); pc.append(p["cls"]); tc.append(g)
    tp, cf, pc, tc = map(np.concatenate, (tp, cf, pc, tc))
    _, _, p, r, _, ap, uc, *_ = ap_per_class(tp, cf, pc, tc)
    return dict(P=p.mean(), R=r.mean(), mAP50=ap[:, 0].mean(), mAP5095=ap.mean(),
                ap50=dict(zip(uc.tolist(), ap[:, 0])), ap5095=dict(zip(uc.tolist(), ap.mean(1))))


def at_conf(tag, img_list=None, classes=None, thr=CONF):
    """Counts at a fixed confidence threshold (IoU 0.5, class must match)."""
    TP = FP = FN = 0; tpc, fpc = [], []
    for s in (img_list or stems):
        g, gb, p = restrict(*GT[s], preds[tag][s], classes)
        k = p["conf"] >= thr
        p = {a: (b[k] if a != "shape" else b) for a, b in p.items()}
        c, _ = match(g, gb, p)
        t = c[:, 0]
        TP += t.sum(); FP += (~t).sum(); FN += len(g) - t.sum()
        tpc += p["conf"][t].tolist(); fpc += p["conf"][~t].tolist()
    return dict(TP=int(TP), FP=int(FP), FN=int(FN), P=TP / max(TP + FP, 1), R=TP / max(TP + FN, 1),
                fp_per_img=FP / len(img_list or stems), tp_conf=tpc, fp_conf=fpc)

# ---------------------------------------------------------------- main table (all 10 classes)
timing = json.load(open(R / "timing.json"))
rows, full = [], {}
for t in COL:
    e = evaluate(t); full[t] = e
    rows.append({"Model": LAB[t], "Precision": e["P"], "Recall": e["R"], "mAP@0.5": e["mAP50"],
                 "mAP@0.5:0.95": e["mAP5095"], "Inference time (ms)": timing[t]["inference_ms"],
                 "Total time/img (ms)": timing[t]["total_ms"], "FPS": timing[t]["fps"]})
main = pd.DataFrame(rows)
main.to_csv(R / "metrics_comparison.csv", index=False, float_format="%.4f")

# shared-class table
srows, shared = [], {}
for t in COL:
    e = evaluate(t, classes=SHARED); shared[t] = e
    srows.append({"Model": LAB[t], "Precision": e["P"], "Recall": e["R"], "mAP@0.5": e["mAP50"], "mAP@0.5:0.95": e["mAP5095"]})
pd.DataFrame(srows).to_csv(R / "metrics_shared_classes.csv", index=False, float_format="%.4f")

# per-class AP50
pc_df = pd.DataFrame({LAB[t]: [full[t]["ap50"].get(i, 0) for i in range(10)] for t in COL}, index=NAMES)
pc_df.to_csv(R / "per_class_ap50.csv", float_format="%.4f")

# ---------------------------------------------------------------- fixed-threshold (conf 0.25) stats
thr = {t: at_conf(t) for t in COL}
thr_sh = {t: at_conf(t, classes=SHARED) for t in COL}
thr_df = pd.DataFrame([{"Model": LAB[t], "TP": thr[t]["TP"], "FP": thr[t]["FP"], "FN": thr[t]["FN"],
                        "Precision@0.25": thr[t]["P"], "Recall@0.25": thr[t]["R"], "FP per image": thr[t]["fp_per_img"],
                        "Mean conf (correct)": np.mean(thr[t]["tp_conf"]), "Mean conf (false)": np.mean(thr[t]["fp_conf"])}
                       for t in COL])
thr_df.to_csv(R / "conf025_stats.csv", index=False, float_format="%.4f")
thr_sh_df = pd.DataFrame([{"Model": LAB[t], "TP": thr_sh[t]["TP"], "FP": thr_sh[t]["FP"], "FN": thr_sh[t]["FN"],
                           "Precision@0.25": thr_sh[t]["P"], "Recall@0.25": thr_sh[t]["R"], "FP per image": thr_sh[t]["fp_per_img"]}
                          for t in COL])
thr_sh_df.to_csv(R / "conf025_stats_shared_classes.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------- recall by object size (conf 0.25 and conf 0.001)
EDGES = [0, 8, 16, 32, 1e9]; BN = ["<8 px", "8-16 px", "16-32 px", ">=32 px"]
size_rows = []
for t in COL:
    for thr_c, lab in [(CONF, "0.25"), (0.001, "0.001")]:
        hits = np.zeros(4); tot = np.zeros(4)
        for s in stems:
            g, gb = GT[s]
            if len(g) == 0:
                continue
            p = preds[t][s]; k = p["conf"] >= thr_c
            p = {a: (b[k] if a != "shape" else b) for a, b in p.items()}
            _, hit = match(g, gb, p)
            sz = np.sqrt((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))
            b = np.digitize(sz, EDGES[1:-1])
            for j in range(4):
                hits[j] += hit[b == j].sum(); tot[j] += (b == j).sum()
        for j in range(4):
            size_rows.append({"Model": LAB[t], "conf": lab, "Size": BN[j], "Objects": int(tot[j]), "Recall@IoU0.5": hits[j] / tot[j]})
size_df = pd.DataFrame(size_rows); size_df.to_csv(R / "recall_by_size.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------- crowded vs sparse scenes
cnt = {s: len(GT[s][0]) for s in stems}
lo, hi = np.percentile(list(cnt.values()), [33.3, 66.7])
groups = {"Sparse (<=%d objects)" % lo: [s for s in stems if cnt[s] <= lo],
          "Crowded (>=%d objects)" % np.ceil(hi): [s for s in stems if cnt[s] >= np.ceil(hi)]}
crowd_rows = []
for gname, lst in groups.items():
    for t in COL:
        e = evaluate(t, lst); a = at_conf(t, lst)
        crowd_rows.append({"Scene type": gname, "Images": len(lst), "Model": LAB[t], "mAP@0.5": e["mAP50"], "mAP@0.5:0.95": e["mAP5095"],
                           "Recall@0.25": a["R"], "Precision@0.25": a["P"], "FP per image": a["fp_per_img"]})
crowd_df = pd.DataFrame(crowd_rows); crowd_df.to_csv(R / "crowded_vs_sparse.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------- figures
# 1. metric comparison bars
fig, ax = plt.subplots(figsize=(6.2, 3.3))
mets = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]; x = np.arange(4); w = 0.36
for j, t in enumerate(COL):
    v = main.loc[j, mets].values.astype(float)
    b = ax.bar(x + (j - .5) * w, v, w, label=LAB[t], color=COL[t])
    ax.bar_label(b, fmt="%.3f", fontsize=8, padding=2)
ax.set_xticks(x); ax.set_xticklabels(mets); ax.set_ylabel("Score"); ax.set_ylim(0, max(main[mets].max()) * 1.2)
ax.set_title("Baseline vs fine-tuned YOLOv8n on the VisDrone test set"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig_metrics_comparison.png", dpi=200); plt.close(fig)

# 2. per-class AP50
fig, ax = plt.subplots(figsize=(6.4, 3.3)); x = np.arange(10)
for j, t in enumerate(COL):
    ax.bar(x + (j - .5) * w, pc_df[LAB[t]].values, w, label=LAB[t], color=COL[t])
ax.set_xticks(x); ax.set_xticklabels(NAMES, rotation=40, ha="right"); ax.set_ylabel("AP@0.5")
ax.set_title("Per-class AP@0.5"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig_per_class_ap50.png", dpi=200); plt.close(fig)

# 3. recall by size + crowded vs sparse
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
d = size_df[size_df.conf == "0.25"]
for j, t in enumerate(COL):
    axs[0].bar(np.arange(4) + (j - .5) * w, d[d.Model == LAB[t]]["Recall@IoU0.5"].values, w, color=COL[t], label=LAB[t])
axs[0].set_xticks(range(4)); axs[0].set_xticklabels(BN); axs[0].set_ylabel("Recall (IoU 0.5, conf 0.25)")
axs[0].set_title("Recall by object size"); axs[0].legend(frameon=False, fontsize=8)
glabs = list(groups)
for j, t in enumerate(COL):
    axs[1].bar(np.arange(2) + (j - .5) * w, [crowd_df[(crowd_df["Scene type"] == g) & (crowd_df.Model == LAB[t])]["mAP@0.5"].iloc[0] for g in glabs], w, color=COL[t])
axs[1].set_xticks(range(2)); axs[1].set_xticklabels([g.replace(" (", "\n(") for g in glabs], fontsize=8); axs[1].set_ylabel("mAP@0.5")
axs[1].set_title("Sparse vs crowded scenes")
fig.tight_layout(); fig.savefig(FIG / "fig_size_crowd.png", dpi=200); plt.close(fig)

# 4. confidence histogram
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, t in zip(axs, COL):
    ax.hist(thr[t]["tp_conf"], bins=np.linspace(.25, 1, 16), alpha=.8, color=COL[t], label="correct")
    ax.hist(thr[t]["fp_conf"], bins=np.linspace(.25, 1, 16), alpha=.7, color="#d95f02", label="false positive")
    ax.set_title(LAB[t]); ax.set_xlabel("Confidence"); ax.legend(frameon=False, fontsize=8)
axs[0].set_ylabel("Detections (test set)")
fig.tight_layout(); fig.savefig(FIG / "fig_confidence_hist.png", dpi=200); plt.close(fig)

# 5. training / validation loss curves
rc = pd.read_csv(Path("runs/finetune/results.csv")); rc.columns = [c.strip() for c in rc.columns]
fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.9))
for ax, k, n in zip(axs, ["box_loss", "cls_loss", "dfl_loss"], ["Box loss", "Class loss", "DFL loss"]):
    ax.plot(rc["epoch"], rc[f"train/{k}"], "o-", color=COL["finetuned"], label="train", ms=3)
    ax.plot(rc["epoch"], rc[f"val/{k}"], "s--", color="#d95f02", label="validation", ms=3)
    ax.set_title(n); ax.set_xlabel("Epoch")
axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig_loss_curves.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- sample detections (5 test images)
rng = random.Random(SEED)
cand = [s for s in stems if 20 <= cnt[s] <= 70]
dense = [s for s in stems if cnt[s] >= 120]
sample = sorted(rng.sample(cand, 4)) + [rng.choice(dense)]
CC = [(230, 25, 75), (60, 180, 75), (255, 200, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128)]


def draw(img, boxes, cls, conf=None, shrink=False):
    im = img.copy()
    for i, (b, c) in enumerate(zip(boxes, cls)):
        col = CC[int(c)][::-1]
        p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(im, p1, p2, col, 1)
        if conf is not None:
            cv2.putText(im, f"{NAMES[int(c)][:4]} {conf[i]:.2f}", (p1[0], max(p1[1] - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.28, col, 1, cv2.LINE_AA)
    return im

Path("sample_detections").mkdir(exist_ok=True)
panels_all, conf_rows = [], []
for n, s in enumerate(sample, 1):
    img = cv2.imread(f"data/test/images/{s}.jpg"); g, gb = GT[s]
    pan = [draw(img, gb, g)]
    for t in COL:
        p = preds[t][s]; k = p["conf"] >= CONF
        pan.append(draw(img, p["xyxy"][k], p["cls"][k], p["conf"][k]))
        c, _ = match(g, gb, {a: (b[k] if a != "shape" else b) for a, b in p.items()})
        tpm = c[:, 0]
        conf_rows.append({"Image": s, "Ground-truth objects": len(g), "Model": LAB[t], "Detections (conf>=0.25)": int(k.sum()),
                          "Correct": int(tpm.sum()), "Mean conf (all)": float(p["conf"][k].mean()) if k.any() else 0.0,
                          "Mean conf (correct)": float(p["conf"][k][tpm].mean()) if tpm.any() else 0.0})
    for im, ttl in zip(pan, ["Ground truth", "Baseline", "Fine-tuned"]):
        cv2.putText(im, ttl, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(im, ttl, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    h = min(im.shape[0] for im in pan)
    tri = np.hstack([cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) for im in pan])
    cv2.imwrite(f"sample_detections/sample{n}_{s}.jpg", tri, [cv2.IMWRITE_JPEG_QUALITY, 92])
    panels_all.append(tri)
W = min(p.shape[1] for p in panels_all)
grid = np.vstack([cv2.resize(p, (W, int(p.shape[0] * W / p.shape[1]))) for p in panels_all])
cv2.imwrite(str(FIG / "fig_sample_detections.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
conf_df = pd.DataFrame(conf_rows); conf_df.to_csv(R / "sample_confidence.csv", index=False, float_format="%.3f")

# ---------------------------------------------------------------- print summary
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\n=== MAIN (10 classes) ===\n", main.round(4).to_string(index=False))
print("\n=== SHARED 6 classes ===\n", pd.DataFrame(srows).round(4).to_string(index=False))
print("\n=== per-class AP50 ===\n", pc_df.round(3))
print("\n=== conf 0.25 ===\n", thr_df.round(4).to_string(index=False))
print("\n=== conf 0.25 shared ===\n", thr_sh_df.round(4).to_string(index=False))
print("\n=== size ===\n", size_df.round(3).to_string(index=False))
print("\n=== crowd ===\n", crowd_df.round(3).to_string(index=False))
print("\n=== sample conf ===\n", conf_df.round(3).to_string(index=False))
json.dump({"sample": sample, "counts": {s: cnt[s] for s in sample}, "crowd_cut": [float(lo), float(hi)]}, open(R / "sample_info.json", "w"), indent=1)
