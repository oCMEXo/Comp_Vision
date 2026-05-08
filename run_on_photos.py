"""Run the Lab 04 acne detector on all real photos in this folder."""
import cv2
import numpy as np
from pathlib import Path

HERE = Path(__file__).parent

# ---------------- detector copied verbatim from notebook Task 5 ----------------
def _merge_close_spots(spots, min_dist=8):
    kept = []
    for (x, y, r) in sorted(spots, key=lambda s: -s[2]):
        if all((x - kx) ** 2 + (y - ky) ** 2 > min_dist ** 2 for kx, ky, _ in kept):
            kept.append((x, y, r))
    return kept


def detect_acne(img):
    """Real-photo tuned variant: more liberal thresholds than the lab default
    because real lesions on peach skin have lower saturation and irregular
    shapes. The lab notebook's defaults stay tuned for the synthetic image."""
    blurred = cv2.bilateralFilter(img, 7, 50, 50)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Lower s_min — real acne can sit at S~50 against peach skin S~25.
    # Tighter v range — drop both shadow (hair, ears) and highlights (background).
    s_min = 45
    v_min, v_max = 60, 230
    redness = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, s_min, v_min]),   np.array([15, 255, v_max])),
        cv2.inRange(hsv, np.array([160, s_min, v_min]), np.array([180, 255, v_max])),
    )

    # Skin-only gate: drop the white/black background that dominates the photos.
    # Background pixels: S < 25 (white) or V < 50 (deep shadow / hair).
    skin_gate = cv2.inRange(hsv, np.array([0, 25, 60]), np.array([180, 255, 240]))
    redness = cv2.bitwise_and(redness, skin_gate)

    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 90)

    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    red_dil = cv2.dilate(redness, dk)
    combined = cv2.bitwise_and(edges, red_dil)

    ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, ck)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    spots = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri == 0 or area < 6:
            continue
        circ = 4 * np.pi * area / (peri ** 2)
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if circ < 0.30 or not (3 <= r <= 35):
            continue
        cy_i, cx_i = int(cy), int(cx)
        if redness[cy_i, cx_i] == 0 and red_dil[cy_i, cx_i] == 0:
            continue
        spots.append((int(cx), int(cy), int(r)))

    spots = _merge_close_spots(spots, min_dist=8)

    if spots:
        n = len(spots)
        mean_r = float(np.mean([r for _, _, r in spots]))
        score = n * mean_r
    else:
        score = 0.0

    if   score <= 30: severity = "Mild"
    elif score <= 80: severity = "Moderate"
    else:             severity = "Severe"

    out = img.copy()
    for i, (cx, cy, r) in enumerate(spots):
        cv2.circle(out, (cx, cy), r + 4, (0, 210, 0), 2)
        cv2.circle(out, (cx, cy), 2, (0, 210, 0), -1)
        cv2.putText(out, str(i + 1), (cx - 5, cy - r - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 210, 0), 1)
    color_map = {"Mild": (0, 200, 50), "Moderate": (0, 140, 210), "Severe": (0, 0, 220)}
    cv2.putText(out, f"{severity} | {len(spots)} spots | score={score:.0f}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_map[severity], 2)
    return out, spots, severity, redness, edges, combined


def main():
    photos = sorted([p for p in HERE.iterdir()
                     if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}
                     and not p.name.startswith(('detected_', 'panel_'))])
    print(f"Found {len(photos)} photos.\n")

    for p in photos:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[skip] {p.name}: cannot decode")
            continue

        h, w = img.shape[:2]
        if max(h, w) > 1024:
            scale = 1024 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))

        annotated, spots, severity, redness, edges, combined = detect_acne(img)

        out_path = HERE / f"detected_{p.stem}.png"
        cv2.imwrite(str(out_path), annotated)

        # Side-by-side panel: original | redness mask | annotated
        red_bgr = cv2.cvtColor(redness, cv2.COLOR_GRAY2BGR)
        edges_bgr = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
        panel = np.hstack([img, red_bgr, edges_bgr, annotated])
        cv2.imwrite(str(HERE / f"panel_{p.stem}.png"), panel)

        score = len(spots) * np.mean([r for _,_,r in spots]) if spots else 0
        print(f"  {p.name:50s}  -->  {severity:9s} | {len(spots):3d} spots  (score={score:.0f})")


if __name__ == "__main__":
    main()
