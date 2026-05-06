"""
Document scanner applied to a real photo of a chocolate bar.
Pipeline:
  1. Downscale for speed.
  2. GrabCut with a centered rectangle to segment the bar from the carpet.
  3. Use minAreaRect on the foreground -> 4 reliable corners of a rotated rectangle.
  4. Order corners (TL, TR, BR, BL), upscale to full resolution.
  5. cv2.getPerspectiveTransform + warpPerspective -> flat scan.
  6. Adaptive threshold for the "clean scan" version.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---- 1. Load + downscale ---------------------------------------------------
img = cv2.imread('/home/claude/work/chocolate.jpg')
H, W = img.shape[:2]
scale = 800.0 / max(H, W)
small = cv2.resize(img, None, fx=scale, fy=scale)
sH, sW = small.shape[:2]

# ---- 2. GrabCut foreground segmentation -----------------------------------
mask = np.zeros((sH, sW), np.uint8)
margin_x, margin_y = int(sW * 0.10), int(sH * 0.10)
rect = (margin_x, margin_y, sW - 2*margin_x, sH - 2*margin_y)
bgd = np.zeros((1, 65), np.float64)
fgd = np.zeros((1, 65), np.float64)
cv2.grabCut(small, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
fg = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)

# Smooth the mask boundary
fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  np.ones((5, 5), np.uint8), iterations=1)

# ---- 3. Largest blob -> minAreaRect ---------------------------------------
contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
best = max(contours, key=cv2.contourArea)
rect_box = cv2.minAreaRect(best)        # ((cx, cy), (w, h), angle)
box = cv2.boxPoints(rect_box)           # 4 corners
print(f"minAreaRect: center={rect_box[0]}, size={rect_box[1]}, angle={rect_box[2]:.1f}")

# ---- 4. Order corners and rescale to original resolution -------------------
def order_corners(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # x - y
    return np.array([pts[np.argmin(s)],   # TL
                     pts[np.argmin(d)],   # TR
                     pts[np.argmax(s)],   # BR
                     pts[np.argmax(d)]])  # BL

corners_small = order_corners(box)
corners = corners_small / scale
print("Corners (full-res):")
for n, p in zip(["TL","TR","BR","BL"], corners):
    print(f"  {n}: ({p[0]:.0f}, {p[1]:.0f})")

# ---- 5. Perspective correction --------------------------------------------
tl, tr, br, bl = corners
width  = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
print(f"Output: {width} x {height}, aspect H/W = {height/width:.2f}")

dst_rect = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst_rect)
scan = cv2.warpPerspective(img, M, (width, height))

# ---- 6. Clean scan look ----------------------------------------------------
scan_gray = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
scan_clean = cv2.adaptiveThreshold(scan_gray, 255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 21, 10)

# ---- Visualisation ---------------------------------------------------------
vis = img.copy()
cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 0), 12)
for p in corners:
    cv2.circle(vis, tuple(p.astype(int)), 22, (0, 0, 255), -1)

cv2.imwrite('/home/claude/work/01_detected.jpg', vis)
cv2.imwrite('/home/claude/work/02_scan_color.jpg', scan)
cv2.imwrite('/home/claude/work/03_scan_clean.jpg', scan_clean)

fig, axes = plt.subplots(1, 4, figsize=(20, 8))
axes[0].imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
axes[0].set_title("Input photo")
axes[0].axis('off')
axes[1].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
axes[1].set_title("Detected corners")
axes[1].axis('off')
axes[2].imshow(cv2.cvtColor(scan, cv2.COLOR_BGR2RGB))
axes[2].set_title(f"Perspective-corrected\n{width}x{height}")
axes[2].axis('off')
axes[3].imshow(scan_clean, cmap='gray')
axes[3].set_title("Adaptive threshold")
axes[3].axis('off')
plt.tight_layout()
plt.savefig('/home/claude/work/result_combined.jpg', dpi=120, bbox_inches='tight')
print("Done.")
