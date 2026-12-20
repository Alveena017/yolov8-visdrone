"""Build demo_input.mp4: a simulated drone fly-over made from real VisDrone test-dev frames.
(Used because a webcam is not available on the machine that produced the demo.)
Usage: python make_demo_input.py img1 img2 img3   (names without extension, from the raw test-dev folder)
"""
import sys, cv2, numpy as np
RAW = "../raw/VisDrone2019-DET-test-dev/images/"
names = sys.argv[1:]
W, H, LONG, N = 960, 540, 1280, 150          # window, image long side, frames per image
out = cv2.VideoWriter("demo_input.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
for n in names:
    im = cv2.imread(RAW + n + ".jpg"); s = LONG / max(im.shape[:2])
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    for i in range(N):
        t = i / (N - 1)
        x = int((w - W) * t); y = int((h - H) * (0.5 + 0.4 * np.sin(np.pi * t)) / 1.0 * 0.9)
        y = min(max(y, 0), h - H)
        out.write(im[y:y + H, x:x + W])
out.release()
