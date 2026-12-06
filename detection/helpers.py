"""Drawing and saving helpers shared by detect.py (laptop) and the cloud server."""

import csv
import os
from datetime import datetime

import cv2

GREEN = (0, 200, 0)
RED = (0, 0, 255)


# ---------------------------------------------------------------------------
# Saving violations
# ---------------------------------------------------------------------------
def save_violation(frame, out_dir, count, max_conf):
    os.makedirs(out_dir, exist_ok=True)
    now = datetime.now()
    name = now.strftime("violation_%Y-%m-%d_%H-%M-%S") + f"_{now.microsecond // 1000:03d}.jpg"
    path = os.path.join(out_dir, name)
    cv2.imwrite(path, frame)

    log_path = os.path.join(out_dir, "log.csv")
    new_file = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["date", "time", "riders_without_helmet", "max_confidence", "photo"])
        writer.writerow([now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), count, f"{max_conf:.2f}", name])
    return path


def find_no_helmet_classes(names):
    """Class ids meaning 'no helmet' (works for 'no_helmet', 'Without Helmet', ...)."""
    ids = set()
    for i, n in names.items():
        n = n.lower().replace("_", " ").replace("-", " ")
        if n.startswith("no ") or "without" in n or "no helmet" in n:
            ids.add(i)
    return ids


def draw_box(frame, box, label, color):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y_text = max(th + 6, y1)
    cv2.rectangle(frame, (x1, y_text - th - 6), (x1 + tw + 6, y_text), color, -1)
    cv2.putText(frame, label, (x1 + 3, y_text - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def draw_panel(frame, fps, helmets, no_helmets, total_violations, alert_active, connected):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 30), (40, 40, 40), -1)
    status = "LIVE" if connected else "NO SIGNAL"
    text = (f"{status} | FPS {fps:4.1f} | Helmet: {helmets}  No helmet: {no_helmets}"
            f" | Violations saved: {total_violations}")
    cv2.putText(frame, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if alert_active:
        cv2.rectangle(frame, (0, h - 40), (w, h), RED, -1)
        cv2.putText(frame, "NO HELMET DETECTED!", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
