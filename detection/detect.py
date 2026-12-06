"""
Helmet Detection - laptop program.

Reads the ESP32-CAM video stream, runs the trained YOLOv8 model, draws boxes
(green = helmet, red = no helmet) and, when a rider without a helmet is seen:
  * sounds the buzzer on the ESP32-CAM
  * saves a photo to the violations/ folder and logs it in violations/log.csv

Examples:
  python detect.py                            # find the ESP32-CAM automatically
  python detect.py --ip 192.168.1.50          # ESP32-CAM at a known IP
  python detect.py --source 0                 # laptop webcam (testing)
  python detect.py --source test_video.mp4    # a video file (testing)

Keys in the video window:  q = quit,  s = save a snapshot,  b = test buzzer
"""

import argparse
import csv
import ipaddress
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np
import requests
from ultralytics import YOLO

from web_dashboard import DashboardState, start_dashboard

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GREEN = (0, 200, 0)
RED = (0, 0, 255)


# ---------------------------------------------------------------------------
# Video reader: always keeps only the newest frame (prevents growing lag)
# ---------------------------------------------------------------------------
class FrameGrabber:
    def __init__(self, source):
        self.source = source
        self.frame = None
        self.frame_id = 0
        self.running = True
        self.connected = False
        self.lock = threading.Lock()
        self.is_file = isinstance(source, str) and os.path.isfile(source)
        is_http = isinstance(source, str) and source.startswith("http")
        self.thread = threading.Thread(target=self._run_mjpeg if is_http else self._run, daemon=True)
        self.thread.start()

    def _store(self, frame):
        with self.lock:
            self.frame = frame
            self.frame_id += 1

    def _run_mjpeg(self):
        """Own MJPEG reader for the ESP32-CAM: only complete JPEG frames are used
        (no half-green frames on a weak WiFi) and a stalled stream is reconnected after 5 s."""
        SOI, EOI = b"\xff\xd8", b"\xff\xd9"
        while self.running:
            try:
                with requests.get(self.source, stream=True, timeout=(3, 5)) as r:
                    r.raise_for_status()
                    print(f"[camera] Connected to {self.source}")
                    self.connected = True
                    buf = b""
                    for chunk in r.iter_content(chunk_size=8192):
                        if not self.running:
                            break
                        buf += chunk
                        while True:
                            start = buf.find(SOI)
                            if start < 0:
                                buf = buf[-1:]
                                break
                            end = buf.find(EOI, start + 2)
                            if end < 0:
                                buf = buf[start:] if len(buf) - start < 2_000_000 else b""
                                break
                            # if a frame was cut off, a newer start marker comes before the end
                            start = buf.rfind(SOI, start, end)
                            jpg, buf = buf[start:end + 2], buf[end + 2:]
                            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                self._store(frame)
            except requests.RequestException as e:
                if self.connected:
                    print(f"[camera] Stream lost ({type(e).__name__}), reconnecting...")
                else:
                    print(f"[camera] Cannot open {self.source}, retrying...")
            self.connected = False
            time.sleep(1)

    def _run(self):
        while self.running:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                print(f"[camera] Cannot open {self.source}, retrying in 2 s...")
                self.connected = False
                time.sleep(2)
                continue
            print(f"[camera] Connected to {self.source}")
            self.connected = True
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    if self.is_file:            # loop the test video
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    print("[camera] Stream lost, reconnecting...")
                    break
                with self.lock:
                    self.frame = frame
                    self.frame_id += 1
                if self.is_file:
                    time.sleep(1 / fps)         # play files at normal speed
            self.connected = False
            cap.release()
            time.sleep(1)

    def read(self):
        with self.lock:
            return self.frame_id, (None if self.frame is None else self.frame.copy())

    def stop(self):
        self.running = False


# ---------------------------------------------------------------------------
# Auto-discovery: find the ESP32-CAM on the WiFi network without an IP address
# ---------------------------------------------------------------------------
CAM_IP = "192.168.137.100"      # fixed address set in the ESP32-CAM code


def is_helmet_cam(ip, timeout=0.8):
    """True if http://<ip>/status answers as our ESP32-CAM."""
    try:
        r = requests.get(f"http://{ip}/status", timeout=timeout)
        return r.ok and r.json().get("device") == "helmet-cam"
    except (requests.RequestException, ValueError):
        return False


def local_subnets():
    """The laptop's own /24 networks, e.g. 192.168.1.0/24."""
    ips = set()
    try:
        import psutil                        # lists every adapter, incl. the laptop's own hotspot
        for addrs in psutil.net_if_addrs().values():
            for a in addrs:
                if a.family == socket.AF_INET:
                    ips.add(a.address)
    except ImportError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))     # no data is sent; just picks the main interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    nets = []
    for ip in ips:
        if ip.startswith("127.") or ip.startswith("169.254."):
            continue
        net = ipaddress.ip_network(f"{ip}/24", strict=False)
        if net not in nets:
            nets.append(net)
    return nets


def find_esp32cam():
    """1) the fixed address CAM_IP (instant), 2) scan the local network. Returns IP or None."""
    if is_helmet_cam(CAM_IP, timeout=2):
        return CAM_IP
    for net in local_subnets():
        hosts = [str(h) for h in net.hosts()]
        with ThreadPoolExecutor(max_workers=64) as pool:
            for ip, ok in zip(hosts, pool.map(is_helmet_cam, hosts)):
                if ok:
                    return ip
    return None


def wait_for_esp32cam():
    print(f"[discover] Connecting to the ESP32-CAM at {CAM_IP}...")
    while True:
        ip = find_esp32cam()
        if ip:
            print(f"[discover] ESP32-CAM is online at {ip}")
            return ip
        print("[discover] Not found yet - is the ESP32-CAM powered and on the same WiFi? Retrying in 3 s...")
        time.sleep(3)


# ---------------------------------------------------------------------------
# Buzzer (HTTP call to the ESP32-CAM, done in the background)
# ---------------------------------------------------------------------------
def trigger_buzzer(ip, ms):
    if not ip:
        return

    def _call():
        try:
            requests.get(f"http://{ip}/buzzer", params={"ms": ms}, timeout=2)
        except requests.RequestException as e:
            print(f"[buzzer] Could not reach ESP32-CAM: {e}")

    threading.Thread(target=_call, daemon=True).start()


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


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Helmet detection with ESP32-CAM + YOLOv8")
    p.add_argument("--ip", help="ESP32-CAM IP address, e.g. 192.168.1.50 "
                                "(default: find it automatically)")
    p.add_argument("--source", help="Other video source: webcam index (0) or a video file. "
                                    "Default: the ESP32-CAM stream")
    p.add_argument("--model", default=os.path.join(BASE_DIR, "models", "best.pt"), help="Trained YOLO model")
    p.add_argument("--conf", type=float, default=0.45, help="Minimum confidence for a detection (0-1)")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument("--confirm-frames", type=int, default=3,
                   help="'No helmet' must be seen in this many frames in a row before an alert")
    p.add_argument("--cooldown", type=float, default=5.0, help="Seconds between two alerts")
    p.add_argument("--buzz-ms", type=int, default=3000, help="Relay/buzzer ON time in milliseconds")
    p.add_argument("--open-browser", action="store_true", help="Open the dashboard in the browser")
    p.add_argument("--out", default=os.path.join(BASE_DIR, "violations"), help="Folder for violation photos")
    p.add_argument("--no-window", action="store_true", help="Do not show the video window")
    p.add_argument("--display-width", type=int, default=960,
                   help="Scale small frames up to this width for a bigger picture (0 = off)")
    p.add_argument("--web-port", type=int, default=8000, help="Web dashboard port (open http://localhost:8000)")
    p.add_argument("--no-web", action="store_true", help="Do not start the web dashboard")
    args = p.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"Model not found: {args.model}\n"
                         "Train it in Colab and copy best.pt into detection/models/")

    # Dashboard first: this also stops a second copy of the program right away
    dashboard = None
    if not args.no_web:
        dashboard = DashboardState(args.out, camera_ip=args.ip,
                                   buzzer_fn=lambda: trigger_buzzer(args.ip, 3000))
        try:
            start_dashboard(dashboard, args.web_port)
        except OSError:
            raise SystemExit(
                f"\n[error] Helmet Detection is ALREADY RUNNING (port {args.web_port} is in use).\n"
                "        The camera can send video to only one program at a time.\n"
                "        Close the other Helmet Detection window (press Q) and start again.")
        print(f"[web] Dashboard: http://localhost:{args.web_port}  "
              f"(phone on same WiFi: http://<laptop-ip>:{args.web_port})")
        if args.open_browser:
            import webbrowser
            webbrowser.open(f"http://localhost:{args.web_port}")

    if args.source is None and not args.ip:
        args.ip = wait_for_esp32cam()          # connects as soon as the camera is online
    if dashboard is not None:
        dashboard.update(None, camera_ip=args.ip)
    if args.source is None:
        source = f"http://{args.ip}:81/stream"
    elif args.source.isdigit():
        source = int(args.source)
    else:
        source = args.source

    model = YOLO(args.model)
    no_helmet_ids = find_no_helmet_classes(model.names)
    if not no_helmet_ids:
        raise SystemExit(f"Could not find a 'no helmet' class in the model: {model.names}")
    print(f"[model] Classes: {model.names} | 'no helmet' ids: {sorted(no_helmet_ids)}")

    grabber = FrameGrabber(source)
    last_id = -1
    streak = 0
    last_alert = 0.0
    total_violations = 0
    fps = 0.0
    t_prev = time.time()
    window = "Helmet Detection (q = quit)"
    if not args.no_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)   # window can be resized / maximised
        cv2.resizeWindow(window, args.display_width or 960, int((args.display_width or 960) * 0.75))

    try:
        while True:
            frame_id, frame = grabber.read()
            if frame is None or frame_id == last_id:
                if not args.no_window and cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                time.sleep(0.005)
                continue
            last_id = frame_id

            # Scale small camera frames up (e.g. 320x240 -> 960x720) so the window,
            # dashboard and saved photos are big and the labels are readable
            if args.display_width and frame.shape[1] < args.display_width:
                s = args.display_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

            result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            helmets, no_helmet_confs = 0, []
            for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                      result.boxes.conf.tolist()):
                cls = int(cls)
                if cls in no_helmet_ids:
                    no_helmet_confs.append(conf)
                    draw_box(frame, box, f"NO HELMET {conf:.2f}", RED)
                else:
                    helmets += 1
                    draw_box(frame, box, f"Helmet {conf:.2f}", GREEN)

            # Alert only after several frames in a row (avoids false alarms)
            streak = streak + 1 if no_helmet_confs else 0
            alert_active = streak >= args.confirm_frames
            now = time.time()
            if alert_active and now - last_alert >= args.cooldown:
                last_alert = now
                trigger_buzzer(args.ip, args.buzz_ms)
                draw_panel(frame, fps, helmets, len(no_helmet_confs), total_violations + 1, True,
                           grabber.connected)
                path = save_violation(frame, args.out, len(no_helmet_confs), max(no_helmet_confs))
                total_violations += 1
                print(f"[ALERT] {len(no_helmet_confs)} rider(s) without helmet -> saved {path}")

            dt = now - t_prev
            t_prev = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1 / dt) if fps else 1 / dt
            draw_panel(frame, fps, helmets, len(no_helmet_confs), total_violations, alert_active,
                       grabber.connected)

            if dashboard is not None:
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                dashboard.update(jpg.tobytes() if ok else None, fps=round(fps, 1), helmets=helmets,
                                 no_helmets=len(no_helmet_confs), violations_session=total_violations,
                                 alert=bool(alert_active), connected=grabber.connected)

            if not args.no_window:
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    os.makedirs(args.out, exist_ok=True)
                    snap = os.path.join(args.out, datetime.now().strftime("snapshot_%Y-%m-%d_%H-%M-%S.jpg"))
                    cv2.imwrite(snap, frame)
                    print(f"[snapshot] saved {snap}")
                if key == ord("b"):
                    trigger_buzzer(args.ip, 500)
    except KeyboardInterrupt:
        pass
    finally:
        grabber.stop()
        cv2.destroyAllWindows()
        print(f"Stopped. Violations saved this session: {total_violations}")


if __name__ == "__main__":
    main()
