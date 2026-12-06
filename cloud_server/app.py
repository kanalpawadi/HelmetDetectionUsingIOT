"""
Helmet Detection - cloud version (runs on Render's free plan, no PyTorch needed).

The ESP32-CAM sends each photo to  POST /api/frame  (body = JPEG).
This server runs the YOLOv8 model (ONNX format, small and fast on CPU), updates the
dashboard and replies {"relay_ms": 3000} when a rider without a helmet is seen,
so the ESP32-CAM switches its relay on. Works with the laptop off.

Environment variables (set in the Render dashboard):
  DEVICE_KEY      same text as DEVICE_KEY in the ESP32-CAM code (stops strangers sending photos)
  RELAY_PASSWORD  password for the "Test relay" button (default: DEVICE_KEY)
"""

import ast
import os
import sys
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "detection"))     # reuse the laptop code
from helpers import GREEN, RED, draw_box, draw_panel, find_no_helmet_classes, save_violation  # noqa: E402
from web_dashboard import DashboardState, start_dashboard  # noqa: E402

PORT = int(os.environ.get("PORT", 7860))
DEVICE_KEY = os.environ.get("DEVICE_KEY", "")
RELAY_PASSWORD = os.environ.get("RELAY_PASSWORD", "") or DEVICE_KEY
CONF = float(os.environ.get("CONF", 0.45))
CONFIRM_FRAMES = int(os.environ.get("CONFIRM_FRAMES", 2))   # fewer frames: the cloud is slower
COOLDOWN = float(os.environ.get("COOLDOWN", 5))
RELAY_MS = int(os.environ.get("RELAY_MS", 3000))
DISPLAY_WIDTH = 960
OUT_DIR = "/tmp/violations" if os.name != "nt" else os.path.join(HERE, "violations")


# ---------------------------------------------------------------- model (ONNX)
class OnnxYolo:
    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1                # the free plan has a small CPU share
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.size = self.sess.get_inputs()[0].shape[2]
        self.names = ast.literal_eval(self.sess.get_modelmeta().custom_metadata_map["names"])

    def predict(self, img, conf):
        """Returns a list of (x1, y1, x2, y2, score, class_id) in img coordinates."""
        h, w = img.shape[:2]
        r = self.size / max(h, w)
        nw, nh = round(w * r), round(h * r)
        px, py = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)       # letterbox
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        out = self.sess.run(None, {self.input: x})[0][0].T            # (anchors, 4 + classes)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        best = scores[np.arange(len(cls)), cls]
        keep = best >= conf
        out, cls, best = out[keep], cls[keep], best[keep]
        if not len(out):
            return []
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x1 = (cx - bw / 2 - px) / r
        y1 = (cy - bh / 2 - py) / r
        rects = np.stack([x1, y1, bw / r, bh / r], 1)
        idx = cv2.dnn.NMSBoxesBatched(rects.tolist(), best.tolist(), cls.tolist(), conf, 0.45)
        dets = []
        for i in np.array(idx).flatten():
            bx, by, ww, hh = rects[i]
            dets.append((max(0, bx), max(0, by), min(w, bx + ww), min(h, by + hh),
                         float(best[i]), int(cls[i])))
        return dets


model = OnnxYolo(os.path.join(HERE, "best.onnx"))
no_helmet_ids = find_no_helmet_classes(model.names)
print(f"[model] Classes: {model.names} | 'no helmet' ids: {sorted(no_helmet_ids)}", flush=True)

lock = threading.Lock()
s = {"streak": 0, "last_alert": 0.0, "total": 0, "fps": 0.0, "t_prev": 0.0,
     "last_frame": 0.0, "pending_relay": 0}


def queue_test_relay():
    """'Test relay' button: the relay switches on with the reply to the next photo."""
    with lock:
        s["pending_relay"] = 500


def on_frame(body, headers):
    if DEVICE_KEY and headers.get("X-Device-Key") != DEVICE_KEY:
        return 401, {"error": "wrong device key"}
    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
    if img is None:
        return 400, {"error": "body must be a JPEG photo"}

    with lock:                                       # one photo at a time
        dets = model.predict(img, CONF)

        # bigger picture for the dashboard and saved photos
        f = DISPLAY_WIDTH / img.shape[1] if img.shape[1] < DISPLAY_WIDTH else 1.0
        frame = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR) if f != 1 else img
        helmets, no_confs = 0, []
        for x1, y1, x2, y2, conf, cls in dets:
            box = (x1 * f, y1 * f, x2 * f, y2 * f)
            if cls in no_helmet_ids:
                no_confs.append(conf)
                draw_box(frame, box, f"NO HELMET {conf:.2f}", RED)
            else:
                helmets += 1
                draw_box(frame, box, f"Helmet {conf:.2f}", GREEN)

        s["streak"] = s["streak"] + 1 if no_confs else 0
        alert = s["streak"] >= CONFIRM_FRAMES
        now = time.time()
        relay_ms, s["pending_relay"] = s["pending_relay"], 0
        if alert and now - s["last_alert"] >= COOLDOWN:
            s["last_alert"] = now
            relay_ms = RELAY_MS
            draw_panel(frame, s["fps"], helmets, len(no_confs), s["total"] + 1, True, True)
            save_violation(frame, OUT_DIR, len(no_confs), max(no_confs))
            s["total"] += 1
            print(f"[ALERT] {len(no_confs)} rider(s) without helmet", flush=True)

        dt = now - s["t_prev"] if s["t_prev"] else 0
        s["t_prev"] = s["last_frame"] = now
        if 0 < dt < 10:
            s["fps"] = 0.8 * s["fps"] + 0.2 / dt if s["fps"] else 1 / dt
        draw_panel(frame, s["fps"], helmets, len(no_confs), s["total"], alert, True)
        fps, total = s["fps"], s["total"]

    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    dashboard.update(jpg.tobytes() if ok else None, fps=round(fps, 1), helmets=helmets,
                     no_helmets=len(no_confs), violations_session=total, alert=bool(alert),
                     connected=True)
    return 200, {"relay_ms": relay_ms, "no_helmet": len(no_confs), "helmet": helmets}


def watchdog():
    """Mark the camera offline when no photo arrived for 10 s."""
    while True:
        time.sleep(1)
        if time.time() - s["last_frame"] > 10 and dashboard.get_stats().get("connected"):
            dashboard.update(dashboard.jpeg, connected=False, fps=0.0, alert=False)


dashboard = DashboardState(OUT_DIR, camera_ip="via internet", buzzer_fn=queue_test_relay,
                           relay_key=RELAY_PASSWORD or None,
                           post_routes={"/api/frame": on_frame})

if __name__ == "__main__":
    if not DEVICE_KEY:
        print("[warning] DEVICE_KEY is not set: anyone could send photos", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    threading.Thread(target=watchdog, daemon=True).start()
    start_dashboard(dashboard, PORT)
    print(f"[web] Dashboard on port {PORT}", flush=True)
    while True:
        time.sleep(3600)
