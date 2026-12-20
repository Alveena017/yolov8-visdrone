"""Real-time detection demo with the fine-tuned YOLOv8n.

Webcam :  python demo.py --source 0 --seconds 18
Video  :  python demo.py --source demo_input.mp4 --seconds 18
Frames are read one by one, passed through the model, drawn (box, class label, confidence)
and shown/recorded with the live FPS in the corner. The output video is written at the
measured processing speed, so it plays back in real time.
"""
import argparse, shutil, subprocess, time
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="best.pt")
ap.add_argument("--source", default="0")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--device", default="cpu")
ap.add_argument("--seconds", type=float, default=18)
ap.add_argument("--out", default="demo_video.mp4")
ap.add_argument("--show", action="store_true", help="open a live window (needs a display)")
a = ap.parse_args()

model = YOLO(a.weights)
cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
assert cap.isOpened(), f"cannot open source {a.source}"
model.predict(cap.read()[1], imgsz=a.imgsz, device=a.device, verbose=False)   # warm-up
if not a.source.isdigit():
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

frames, fps, t_start = [], 0.0, time.time()
while time.time() - t_start < a.seconds:
    t0 = time.time()
    ok, frame = cap.read()
    if not ok:
        if a.source.isdigit():
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue          # loop a video file
    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
    out = r.plot(line_width=1, font_size=7)
    inst = 1 / (time.time() - t0)
    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
    txt = f"FPS: {fps:4.1f}   Objects: {len(r.boxes)}"
    cv2.rectangle(out, (0, 0), (330, 34), (0, 0, 0), -1)
    cv2.putText(out, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    frames.append(out)
    if a.show:
        cv2.imshow("YOLOv8 demo", out)
        if cv2.waitKey(1) == 27:
            break
cap.release()

elapsed = time.time() - t_start
avg_fps = len(frames) / elapsed
h, w = frames[0].shape[:2]
tmp = a.out.replace(".mp4", "_raw.mp4")
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), avg_fps, (w, h))
for f in frames:
    vw.write(f)
vw.release()
if shutil.which("ffmpeg"):       # H.264 so it plays everywhere
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", a.out], check=True)
else:
    shutil.move(tmp, a.out)
print(f"{len(frames)} frames, {elapsed:.1f}s, average {avg_fps:.1f} FPS -> {a.out}")
