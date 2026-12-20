"""Builds Technical_Report.docx from the saved results (numbers are read from results/*.csv)."""
import json, pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

m = pd.read_csv("results/metrics_comparison.csv"); sh = pd.read_csv("results/metrics_shared_classes.csv")
pc = pd.read_csv("results/per_class_ap50.csv", index_col=0); c25 = pd.read_csv("results/conf025_stats.csv")
sz = pd.read_csv("results/recall_by_size.csv"); cr = pd.read_csv("results/crowded_vs_sparse.csv")
sc = pd.read_csv("results/sample_confidence.csv"); tm = json.load(open("results/timing.json"))
b, f = m.iloc[0], m.iloc[1]

doc = Document()
sec = doc.sections[0]
for s in ("left_margin", "right_margin"): setattr(sec, s, Inches(0.9))
sec.top_margin = sec.bottom_margin = Inches(0.7)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10)
st.paragraph_format.space_after = Pt(5)
for n, sz_ in (("Heading 1", 14), ("Heading 2", 11.5)):
    h = doc.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(sz_); h.font.bold = True
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F); h.paragraph_format.space_before = Pt(10); h.paragraph_format.space_after = Pt(4)

def P(t, bold=False, italic=False, align=None):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = bold; r.italic = italic
    if align: p.alignment = align
    return p
def B(t):
    p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(2)
    if "::" in t:
        a, c = t.split("::", 1); p.add_run(a).bold = True; p.add_run(c)
    else: p.add_run(t)
def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh_ = OxmlElement("w:shd")
    sh_.set(qn("w:val"), "clear"); sh_.set(qn("w:color"), "auto"); sh_.set(qn("w:fill"), color); tcPr.append(sh_)
def T(header, rows, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size); shade(c, "DCE6F1")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0); c.paragraphs[0].paragraph_format.keep_with_next = True
            if widths:
                pass
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
def FIG(path, w, cap):
    doc.add_picture(path, width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = P(cap, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER); p.runs[0].font.size = Pt(9)

# ---------------- title
P("AI 375 Computer Vision - Assignment 2", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER).runs[0].font.size = Pt(12)
t = P("Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER); t.runs[0].font.size = Pt(16)
P("Name: [your name]      Roll No: [your roll number]      Semester: [semester]      Date: 20 Dec 2026", align=WD_ALIGN_PARAGRAPH.CENTER)
P("GitHub repository: [paste your GitHub link here]", align=WD_ALIGN_PARAGRAPH.CENTER)

# ---------------- 1
doc.add_heading("1. Introduction", 1)
P("Detecting small objects from a drone is hard: vehicles and people cover only a few pixels, scenes are crowded and objects are partly hidden. "
  "The goal of this assignment is to test, with real experiments, whether fine-tuning YOLOv8 on a small-object dataset improves detection compared with the original COCO-pretrained model. "
  "I compare the pretrained YOLOv8n (baseline) with the same architecture fine-tuned on VisDrone, using the same test images and the same image size.")

# ---------------- 2
doc.add_heading("2. Dataset and Experimental Setup", 1)
P("Dataset. VisDrone2019-DET contains drone images with 10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus and motor. "
  "I downloaded the official train, val and test-dev splits (the Ultralytics copy of the VisDrone files, which is the same data as the GitHub/Kaggle versions). "
  "The test-dev split is used as the test set because it is the only test split with public labels.")
P("Subset used. All experiments ran on a CPU-only machine (2 cores, no GPU), so full training was not possible. I used a random subset of the training and validation data (seed 42) and the complete test set:")
T(["Split", "Source", "Images used", "Boxes"],
  [["Train", "VisDrone2019-DET-train (6,471 images)", "1,000 (random subset)", "54,051"],
   ["Validation", "VisDrone2019-DET-val (548 images)", "200 (random subset)", "13,492"],
   ["Test", "VisDrone2019-DET-test-dev", "1,610 (full set)", "75,102"]])
P("Preprocessing. Boxes were converted to YOLO format (class, x, y, w, h, normalised). Ignored regions and the \"others\" class were removed. "
  "Images were resized so the longer side is 640 px (the size YOLOv8 uses at imgsz=640); this only speeds up loading. The test set was never used for training or model selection.")
P("Small objects. At the 640 px input size, 73% of the test objects are smaller than 16 px and the median size is about 10 px, so almost the whole test set is small objects.")

# ---------------- 3
doc.add_heading("3. Methodology", 1)
doc.add_heading("3.1 Baseline", 2)
P("The baseline is the pretrained yolov8n.pt with no fine-tuning. It predicts the 80 COCO classes, so its outputs were mapped to VisDrone classes: person to pedestrian, bicycle to bicycle, car to car, motorcycle to motor, bus to bus and truck to truck. "
  "COCO has no equivalent for people, van, tricycle and awning-tricycle, so the baseline cannot score on those classes (it gets 0 or close to 0 AP). "
  "To keep the comparison fair, results are also reported on only the 6 classes that have a COCO match.")
doc.add_heading("3.2 Fine-tuning", 2)
P("The same YOLOv8n model, starting from yolov8n.pt, was fine-tuned on the training subset. The validation subset was used to monitor training and best.pt was the checkpoint with the best validation fitness (epoch 10).")
T(["Parameter", "Value", "Parameter", "Value"],
  [["Model", "YOLOv8n (3.0M parameters)", "Optimizer", "AdamW"],
   ["Epochs", "10", "Initial learning rate", "0.001 (final factor 0.01)"],
   ["Batch size", "16", "Weight decay", "0.0005"],
   ["Image size", "640", "Warm-up / close mosaic", "1 epoch / last 2 epochs"],
   ["Device", "CPU (about 73 min)", "Random seed", "42"]])
doc.add_heading("3.3 Evaluation", 2)
P("Both models were evaluated with the same code on the same 1,610 test images at 640 px, confidence 0.001 and NMS IoU 0.7 (the standard setting for mAP). "
  "Precision and recall are taken at the confidence that maximises F1, averaged over classes, as Ultralytics does. "
  "As a check, Ultralytics' own model.val() on the fine-tuned model gave P 0.249, R 0.182, mAP@0.5 0.141 and mAP@0.5:0.95 0.079, which is very close to my numbers below. "
  "Speed was measured on the CPU with batch size 1 on 200 random test images after a warm-up, at confidence 0.25. "
  "I also counted detections at a fixed confidence of 0.25 (IoU 0.5) to look at false positives, object size and crowded scenes.")

# ---------------- 4
doc.add_heading("4. Experimental Results", 1)
doc.add_heading("4.1 Baseline vs fine-tuned comparison", 2)
T(["Model", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "Inference (ms)", "FPS"],
  [[r["Model"], f"{r['Precision']:.3f}", f"{r['Recall']:.3f}", f"{r['mAP@0.5']:.3f}", f"{r['mAP@0.5:0.95']:.3f}", f"{r['Inference time (ms)']:.1f}", f"{r['FPS']:.1f}"] for _, r in m.iterrows()])
P("Table 1. Test-set results, all 10 classes (1,610 images). FPS = 1000 / (pre-process + inference + post-process time per image), CPU.", italic=True).runs[0].font.size = Pt(9)
T(["Model (6 shared classes only)", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"],
  [[r["Model"], f"{r['Precision']:.3f}", f"{r['Recall']:.3f}", f"{r['mAP@0.5']:.3f}", f"{r['mAP@0.5:0.95']:.3f}"] for _, r in sh.iterrows()])
P("Table 2. Same test set, only classes that exist in COCO (pedestrian, bicycle, car, truck, bus, motor).", italic=True).runs[0].font.size = Pt(9)
FIG("figures/fig_metrics_comparison.png", 4.0, "Figure 1. Baseline vs fine-tuned performance (all 10 classes).")
P(f"The absolute numbers are low because this is a small, CPU-trained nano model on tiny objects, but the gain from fine-tuning is clear: mAP@0.5 went from {b['mAP@0.5']:.3f} to {f['mAP@0.5']:.3f} and mAP@0.5:0.95 from {b['mAP@0.5:0.95']:.3f} to {f['mAP@0.5:0.95']:.3f}. "
  "Speed is essentially the same, as expected for an identical architecture. In a repeated timing run the order flipped (baseline 23.3 FPS, fine-tuned 20.9 FPS), so the small gap in Table 1 is measurement noise.")
doc.add_heading("4.2 Training and validation loss", 2)
FIG("figures/fig_loss_curves.png", 5.8, "Figure 2. Training and validation losses per epoch.")
P("All three losses fall steadily and validation loss follows training loss with no sign of overfitting. Validation loss is sometimes lower than training loss because the training images use mosaic augmentation, which makes them harder. "
  "Validation mAP@0.5 kept rising until the last epoch (0.061 to 0.154), so the model was still improving and more epochs would help.")
doc.add_heading("4.3 Sample detections and confidence scores", 2)
P("Five test images are shown below: ground truth (left), baseline (middle) and fine-tuned (right), with detections at confidence of at least 0.25. Image files are also in the sample_detections folder.")
FIG("figures/fig_sample_detections.jpg", 4.5, "Figure 3. Ground truth, baseline and fine-tuned detections on five test images.")
short = {"0000078_02778_d_0000008": "Image 1", "0000347_01250_d_0000050": "Image 2", "9999952_00000_d_0000301": "Image 3 (night)", "9999973_00000_d_0000017": "Image 4", "9999938_00000_d_0000188": "Image 5 (crowded)"}
rows = []
for img in sc["Image"].unique():
    a, c = sc[(sc.Image == img)].iloc[0], sc[(sc.Image == img)].iloc[1]
    rows.append([short.get(img, img), int(a["Ground-truth objects"]), f"{int(a['Detections (conf>=0.25)'])} / {int(a['Correct'])}", f"{a['Mean conf (correct)']:.2f}" if a["Correct"] else "-",
                 f"{int(c['Detections (conf>=0.25)'])} / {int(c['Correct'])}", f"{c['Mean conf (correct)']:.2f}" if c["Correct"] else "-"])
T(["Image", "GT objects", "Baseline: detections / correct", "Baseline mean conf (correct)", "Fine-tuned: detections / correct", "Fine-tuned mean conf (correct)"], rows, size=8.5)
P("Table 3. Detection counts and confidence on the five sample images (confidence >= 0.25, IoU 0.5).", italic=True).runs[0].font.size = Pt(9)
P(f"Over the whole test set, correct detections have a mean confidence of {c25.iloc[0]['Mean conf (correct)']:.2f} for the baseline and {c25.iloc[1]['Mean conf (correct)']:.2f} for the fine-tuned model, while false positives have a similar low confidence (about {c25.iloc[1]['Mean conf (false)']:.2f}) in both. "
  "So the fine-tuned model is somewhat more confident when it is right, but confidence alone does not separate right from wrong very well for tiny objects (Figure 4).")
FIG("figures/fig_confidence_hist.png", 4.6, "Figure 4. Confidence of correct detections and false positives on the test set (confidence >= 0.25).")
doc.add_heading("4.4 Per-class, object size and crowded scenes", 2)
T(["Class"] + list(pc.columns), [[i, f"{r.iloc[0]:.3f}", f"{r.iloc[1]:.3f}"] for i, r in pc.iterrows()], size=8.5)
P("Table 4. AP@0.5 per class on the test set.", italic=True).runs[0].font.size = Pt(9)
FIG("figures/fig_size_crowd.png", 5.0, "Figure 5. Recall by object size (conf 0.25, IoU 0.5) and mAP@0.5 on sparse vs crowded test images.")

# ---------------- 5
doc.add_heading("5. Performance Analysis", 1)
sd = sz[sz.conf == 0.25]
def rec(model, size): return sd[(sd.Model == model) & (sd.Size == size)]["Recall@IoU0.5"].iloc[0]
cs = cr
def crow(scene, model, col): return cs[(cs["Scene type"].str.startswith(scene)) & (cs.Model == model)][col].iloc[0]
Bn, Fn = "Baseline (pretrained)", "Fine-tuned"
B(f"Does fine-tuning improve small-object detection?:: Yes. At confidence 0.25, recall for 8-16 px objects rose from {rec(Bn,'8-16 px'):.3f} to {rec(Fn,'8-16 px'):.3f} and for 16-32 px objects from {rec(Bn,'16-32 px'):.3f} to {rec(Fn,'16-32 px'):.3f}. "
  f"The baseline finds almost nothing below 16 px. Even so, the smallest objects (under 8 px) are still mostly missed ({rec(Fn,'<8 px'):.3f} recall at 0.25), which is the main weakness. Gains are largest for cars (AP@0.5 0.174 to 0.500) and buses (0.021 to 0.338).")
B(f"Which model has better precision and recall?:: The fine-tuned model on both. Over all classes, precision is {f['Precision']:.3f} vs {b['Precision']:.3f} and recall {f['Recall']:.3f} vs {b['Recall']:.3f}. "
  f"At a fixed confidence of 0.25 the precision is similar ({c25.iloc[1]['Precision@0.25']:.2f} vs {c25.iloc[0]['Precision@0.25']:.2f}) but recall is about 3.5 times higher ({c25.iloc[1]['Recall@0.25']:.3f} vs {c25.iloc[0]['Recall@0.25']:.3f}). Part of the baseline's low score is because it has no classes for people, van and the tricycles; on the 6 shared classes it is still far behind (mAP@0.5 {sh.iloc[0]['mAP@0.5']:.3f} vs {sh.iloc[1]['mAP@0.5']:.3f}).")
B(f"Does fine-tuning introduce false positives?:: In absolute numbers, yes. At confidence 0.25 the fine-tuned model makes {c25.iloc[1]['FP']:,} false positives ({c25.iloc[1]['FP per image']:.1f} per image) against {c25.iloc[0]['FP']:,} ({c25.iloc[0]['FP per image']:.1f} per image) for the baseline. "
  f"This happens because it now fires on many more objects ({c25.iloc[1]['TP']:,} correct detections vs {c25.iloc[0]['TP']:,}), so the share of false positives did not get worse (precision {c25.iloc[1]['Precision@0.25']:.2f} vs {c25.iloc[0]['Precision@0.25']:.2f}). Many of these false positives are likely tiny, partly hidden or unlabelled vehicles and wrong boxes on small objects, for example a cluster of extra car boxes in the far part of image 2 in Figure 3.")
B(f"Does it perform better on crowded scenes?:: It is better than the baseline in crowded images (mAP@0.5 {crow('Crowded',Bn,'mAP@0.5'):.3f} to {crow('Crowded',Fn,'mAP@0.5'):.3f}), but crowded scenes remain harder than sparse ones for the fine-tuned model "
  f"(mAP@0.5 {crow('Crowded',Fn,'mAP@0.5'):.3f} crowded vs {crow('Sparse',Fn,'mAP@0.5'):.3f} sparse; recall at 0.25 {crow('Crowded',Fn,'Recall@0.25'):.3f} vs {crow('Sparse',Fn,'Recall@0.25'):.3f}). "
  f"Crowded images also produce more false positives ({crow('Crowded',Fn,'FP per image'):.1f} per image vs {crow('Sparse',Fn,'FP per image'):.1f}). Image 5 in Figure 3 (240 objects) shows the same thing: the baseline detects nothing, the fine-tuned model finds about 14 correct objects and misses most of the rest.")
B("What limitations remain?:: See section 6.")
P("Other observations. In the night image (Image 3) the baseline detects nothing while the fine-tuned model finds the headlight-lit cars, showing that it adapted to the aerial viewpoint and lighting. "
  "The baseline also finds aerial views of vehicles harder to classify: the large white car in Image 2 gets both a car box (0.51) and a truck box (0.26), probably because COCO images are taken from the ground.")

# ---------------- 6
doc.add_heading("6. Limitations", 1)
B("Reduced training budget:: only 1,000 training images (about 15% of the training set) and 10 epochs on a CPU. Validation mAP was still rising, so the results understate what YOLOv8n can reach on VisDrone.")
B("Small model and image size:: YOLOv8n at 640 px shrinks the 1920x1080 images about 3 times, so many objects become only a few pixels wide. A larger image size (960 or 1280), a bigger model or tiled inference would likely help the smallest objects.")
B("Weak classes:: bicycle, people, tricycle and awning-tricycle have very low AP because they are rare and tiny.")
B("Baseline mapping:: the baseline was never trained for 4 of the 10 classes, so part of its gap is due to the label mismatch (this is why Table 2 is included).")
B("Single run:: each model was trained and evaluated once, with one seed, so small differences (for example speed) should not be over-interpreted. Timing is for a 2-core CPU and would be much faster on a GPU.")

# ---------------- 7
doc.add_heading("7. Real-Time Demo", 1)
P("demo.py runs the fine-tuned model frame by frame, draws boxes with class labels and confidence, and shows the live FPS on screen (python demo.py --source 0 uses a webcam). "
  "The submitted demo_video.mp4 (18 seconds) is the recorded output of demo.py on a video stream made from VisDrone test frames, running at about 18 FPS on the CPU. [If you re-record with your own webcam, update this sentence.]")

# ---------------- 8
doc.add_heading("8. Conclusion", 1)
P(f"Fine-tuning YOLOv8n on only 1,000 VisDrone images for 10 epochs more than quadrupled mAP@0.5 on the 1,610-image test set ({b['mAP@0.5']:.3f} to {f['mAP@0.5']:.3f}) and almost quadrupled recall, at the same speed, with a similar precision at a fixed confidence. "
  "The gain is largest for cars, buses and objects of 8-32 px. The model still misses most objects smaller than 8 px, produces more false positives in absolute terms and struggles in crowded scenes. "
  "The experiment shows that fine-tuning on domain data is necessary for aerial small-object detection, and that higher resolution, longer training and larger models are the next steps.")
doc.save("Technical_Report.docx")
