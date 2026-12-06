"""
Simple web dashboard for helmet detection (built-in Python only, no extra installs).

Open http://localhost:8000 on the laptop, or http://<laptop-ip>:8000 from a phone
on the same WiFi.

  /                   dashboard page
  /video              live detection video (MJPEG, with boxes)
  /api/stats          JSON: fps, counts, camera status
  /api/violations     JSON: latest violations from log.csv
  /api/buzzer         test the relay on the ESP32-CAM
  /violations/<file>  saved violation photos
"""

import csv
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse


class DashboardState:
    """Shared between the detection loop and the web server."""

    def __init__(self, violations_dir, camera_ip=None, buzzer_fn=None, relay_key=None, post_routes=None):
        self.violations_dir = violations_dir
        self.camera_ip = camera_ip
        self.buzzer_fn = buzzer_fn
        self.relay_key = relay_key          # if set, the relay button asks for this password
        self.post_routes = post_routes or {}  # extra POST routes: path -> fn(body, headers) -> (code, dict)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpeg = None
        self.frame_no = 0
        self.stats = {
            "fps": 0.0, "helmets": 0, "no_helmets": 0, "violations_session": 0,
            "alert": False, "connected": False, "camera_ip": camera_ip,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    def update(self, jpeg_bytes, **stats):
        with self.cond:
            self.jpeg = jpeg_bytes
            self.frame_no += 1
            self.stats.update(stats)
            self.cond.notify_all()

    def wait_frame(self, last_no, timeout=2.0):
        with self.cond:
            if self.frame_no == last_no:
                self.cond.wait(timeout)
            return self.frame_no, self.jpeg

    def get_stats(self):
        with self.lock:
            return dict(self.stats)

    def recent_violations(self, limit=12):
        log_path = os.path.join(self.violations_dir, "log.csv")
        if not os.path.exists(log_path):
            return [], 0
        with open(log_path, newline="") as f:
            rows = list(csv.DictReader(f))
        return list(reversed(rows[-limit:])), len(rows)


PAGE = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Helmet Detection</title>
<style>
  :root { --bg:#f4f5f7; --card:#fff; --text:#1d2330; --muted:#6b7280; --line:#e5e7eb;
          --green:#16a34a; --red:#dc2626; --blue:#2563eb; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
         background:var(--bg); color:var(--text); }
  header { background:var(--card); border-bottom:1px solid var(--line); padding:14px 24px;
           display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  header h1 { font-size:20px; margin:0; flex:1; }
  .pill { font-size:13px; padding:4px 10px; border-radius:999px; background:#eef2ff; color:var(--blue); }
  .pill.ok { background:#dcfce7; color:var(--green); }
  .pill.bad { background:#fee2e2; color:var(--red); }
  main { max-width:1700px; margin:16px auto; padding:0 16px; display:grid;
         grid-template-columns: 3fr 1fr; gap:16px; }
  @media (max-width: 1000px) { main { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }
  .card h2 { font-size:15px; margin:0 0 12px; color:var(--muted); font-weight:600; }
  .video { width:100%; max-height:calc(100vh - 170px); border-radius:8px; background:#111;
           aspect-ratio:4/3; object-fit:contain; display:block; cursor:zoom-in; }
  .video:fullscreen { max-height:none; border-radius:0; cursor:zoom-out; }
  .hint { font-size:12px; color:var(--muted); font-weight:400; }
  .alert { margin-top:12px; padding:10px 14px; border-radius:8px; font-weight:700; text-align:center;
           background:#dcfce7; color:var(--green); }
  .alert.on { background:var(--red); color:#fff; animation:blink 1s infinite; }
  @keyframes blink { 50% { opacity:.6; } }
  .stats { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .stat { border:1px solid var(--line); border-radius:10px; padding:12px; }
  .stat .v { font-size:28px; font-weight:700; font-variant-numeric:tabular-nums; }
  .stat .l { font-size:12px; color:var(--muted); }
  .v.green { color:var(--green); } .v.red { color:var(--red); }
  button { margin-top:14px; width:100%; padding:11px; border:0; border-radius:8px; font-size:15px;
           font-weight:600; background:var(--blue); color:#fff; cursor:pointer; }
  button:disabled { background:#9ca3af; cursor:default; }
  .side { display:flex; flex-direction:column; gap:20px; }
  .full { grid-column:1 / -1; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(180px,1fr)); gap:12px; }
  .shot { border:1px solid var(--line); border-radius:8px; overflow:hidden; background:#fafafa; }
  .shot img { width:100%; display:block; aspect-ratio:4/3; object-fit:cover; }
  .shot div { padding:6px 8px; font-size:12px; color:var(--muted); }
  .shot b { color:var(--red); }
  .empty { color:var(--muted); font-size:14px; }
  small.note { color:var(--muted); display:block; margin-top:8px; }
  .relay { margin-top:10px; padding:10px 14px; border-radius:8px; font-weight:700; text-align:center;
           background:#f3f4f6; color:var(--muted); display:none; }
  .relay.on { background:#fef3c7; color:#b45309; }
  /* phones: smaller header and numbers, room for the browser's bottom bar */
  @media (max-width: 700px) {
    header { padding:10px 14px; gap:8px; }
    header h1 { font-size:17px; flex-basis:100%; }
    .pill { font-size:12px; }
    main { margin:10px auto; padding:0 10px; gap:10px; }
    .card { padding:12px; }
    .video { max-height:none; }
    .stat { padding:9px; }
    .stat .v { font-size:22px; }
    body { padding-bottom:110px; }
  }
</style></head>
<body>
<header>
  <h1>&#x1F3CD;&#xFE0F; Helmet Detection</h1>
  <span id="cam" class="pill">Camera: ...</span>
  <span id="fps" class="pill">FPS: 0</span>
  <span id="relaypill" class="pill" style="display:none">Relay: OFF</span>
</header>
<main>
  <section class="card">
    <h2>Live camera <span class="hint">(click the video for full screen)</span></h2>
    <img id="video" class="video" src="/video" alt="Live detection video">
    <div id="alert" class="alert">No violation</div>
    <div id="relay" class="relay">Relay OFF</div>
  </section>

  <div class="side">
    <section class="card">
      <h2>Right now</h2>
      <div class="stats">
        <div class="stat"><div id="helmets" class="v green">0</div><div class="l">With helmet</div></div>
        <div class="stat"><div id="nohelmets" class="v red">0</div><div class="l">Without helmet</div></div>
        <div class="stat"><div id="session" class="v">0</div><div class="l">Violations (since start)</div></div>
        <div class="stat"><div id="total" class="v">0</div><div class="l">Violations total</div></div>
      </div>
      <button id="buzz">Test relay</button>
      <small class="note" id="started"></small>
    </section>
  </div>

  <section class="card full">
    <h2>Latest violations</h2>
    <div id="shots" class="grid"><div class="empty">No violations saved yet.</div></div>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
let lastTotal = -1;

async function refreshStats() {
  try {
    const s = await (await fetch('/api/stats')).json();
    $('fps').textContent = 'FPS: ' + s.fps.toFixed(1);
    const cam = $('cam');
    cam.textContent = s.connected ? 'Camera: online' + (s.camera_ip ? ' (' + s.camera_ip + ')' : '')
                                  : 'Camera: offline';
    cam.className = 'pill ' + (s.connected ? 'ok' : 'bad');
    $('helmets').textContent = s.helmets;
    $('nohelmets').textContent = s.no_helmets;
    $('session').textContent = s.violations_session;
    const a = $('alert');
    a.textContent = s.alert ? 'NO HELMET DETECTED!'
                  : (s.helmets > 0 ? 'Helmet OK' : 'No violation');
    a.className = 'alert' + (s.alert ? ' on' : '');
    if ('relay' in s) {                      // cloud version: live relay state
      const r = $('relay'), rp = $('relaypill');
      r.style.display = 'block'; rp.style.display = '';
      r.textContent = s.relay ? 'Relay ON' : 'Relay OFF';
      r.className = 'relay' + (s.relay ? ' on' : '');
      rp.textContent = 'Relay: ' + (s.relay ? 'ON' : 'OFF');
      rp.className = 'pill' + (s.relay ? ' bad' : '');
    }
    $('started').textContent = 'Running since ' + s.started;
    $('buzz').disabled = !s.camera_ip;
    if (!s.camera_ip) $('buzz').textContent = 'Relay (ESP32-CAM only)';
  } catch (e) {
    $('cam').textContent = 'Program not running'; $('cam').className = 'pill bad';
  }
}

async function refreshViolations() {
  try {
    const v = await (await fetch('/api/violations')).json();
    $('total').textContent = v.total;
    if (v.total === lastTotal) return;
    lastTotal = v.total;
    const box = $('shots');
    if (!v.items.length) { box.innerHTML = '<div class="empty">No violations saved yet.</div>'; return; }
    box.innerHTML = v.items.map(r => `
      <a class="shot" href="/violations/${encodeURIComponent(r.photo)}" target="_blank">
        <img src="/violations/${encodeURIComponent(r.photo)}" loading="lazy" alt="violation photo">
        <div>${r.date} ${r.time}<br><b>${r.riders_without_helmet} without helmet</b> &middot; ${r.max_confidence}</div>
      </a>`).join('');
  } catch (e) {}
}

$('buzz').onclick = async () => {
  $('buzz').disabled = true;
  try {
    let r = await fetch('/api/buzzer', {method: 'POST', headers: {'X-Key': localStorage.relayKey || ''}});
    if (r.status === 401) {
      const k = prompt('Relay password:');
      if (k) {
        localStorage.relayKey = k;
        r = await fetch('/api/buzzer', {method: 'POST', headers: {'X-Key': k}});
        if (r.status === 401) { localStorage.removeItem('relayKey'); alert('Wrong password'); }
      }
    } else if (r.status === 403) alert('The relay can only be switched from the local network.');
  } finally {
    setTimeout(() => $('buzz').disabled = false, 800);
  }
};

$('video').onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $('video').requestFullscreen();
};

refreshStats(); refreshViolations();
setInterval(refreshStats, 1000);
setInterval(refreshViolations, 3000);
</script>
</body></html>
"""


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # keep the terminal quiet
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj):
            self._send(200, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/video":
                self._stream()
            elif path == "/api/stats":
                self._json(state.get_stats())
            elif path == "/api/violations":
                items, total = state.recent_violations()
                self._json({"items": items, "total": total})
            elif path.startswith("/violations/"):
                self._photo(unquote(path[len("/violations/"):]))
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            path = urlparse(self.path).path
            if path in state.post_routes:
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if 0 < n <= 2_000_000 else b""
                code, obj = state.post_routes[path](body, self.headers)
                return self._send(code, json.dumps(obj).encode(), "application/json")
            # Visitors through the Cloudflare public link may watch, but not switch the relay.
            if self.headers.get("Cf-Connecting-IP"):
                return self._send(403, b"Relay control is only allowed on the local network",
                                  "text/plain")
            if path == "/api/buzzer" and state.buzzer_fn:
                if state.relay_key and self.headers.get("X-Key") != state.relay_key:
                    return self._send(401, b"Wrong password", "text/plain")
                state.buzzer_fn()
                self._json({"buzzer": "on"})
            else:
                self._send(404, b"Not found", "text/plain")

        def _photo(self, name):
            # only plain file names from the violations folder (no ../ tricks)
            if os.path.basename(name) != name or not name.lower().endswith(".jpg"):
                return self._send(404, b"Not found", "text/plain")
            p = os.path.join(state.violations_dir, name)
            if not os.path.isfile(p):
                return self._send(404, b"Not found", "text/plain")
            with open(p, "rb") as f:
                self._send(200, f.read(), "image/jpeg")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    last, jpg = state.wait_frame(last)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (ConnectionError, OSError):
                pass                           # browser tab closed

    return Handler


class _Server(ThreadingHTTPServer):
    # On Windows "reuse address" lets two programs share a port; turn it off so a
    # second copy of the project is detected instead of silently starting.
    allow_reuse_address = False


def start_dashboard(state, port=8000):
    server = _Server(("0.0.0.0", port), make_handler(state))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
