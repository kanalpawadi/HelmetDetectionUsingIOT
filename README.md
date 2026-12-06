# Helmet Detection using ESP32-CAM and YOLOv8

An IoT system that checks whether a bike rider is **wearing a helmet**.
The **ESP32-CAM** streams live video over WiFi. A **YOLOv8** model, trained on **Google Colab**,
runs on a laptop and detects riders with and without a helmet. When a rider **without a helmet** is
found, the system **switches on a relay** on the ESP32-CAM (to drive a siren, lamp or buzzer) and
**saves a photo** of the violation. A **web dashboard** shows the live video, counts and saved photos.

```
 ┌──────────────┐   WiFi video (MJPEG)    ┌──────────────────────────┐
 │  ESP32-CAM   │ ──────────────────────► │  Laptop (Python)         │
 │  + relay     │                         │  YOLOv8 model (best.pt)  │
 │              │ ◄────────────────────── │  boxes, violation photos │
 └──────────────┘   /relay?ms=3000        │  web dashboard :8000     │
                                          └──────────────────────────┘
        Model trained on Google Colab (free GPU) ─► best.pt
```

## Project files

| Path | What it is |
|---|---|
| `Start_Helmet_Detection.bat` | Double-click to run everything (first run sets up the virtual environment) |
| `Start_Public_Link.bat` | Double-click to get a free public link to the dashboard (Cloudflare) |
| `esp32_cam/esp32_cam_stream/esp32_cam_stream.ino` | ESP32-CAM firmware: video stream, relay control, status |
| `colab/helmet_training.ipynb` | Google Colab notebook: dataset conversion, training, evaluation |
| `detection/detect.py` | Laptop program: live detection, relay alert, saving photos |
| `detection/web_dashboard.py` | Web dashboard (built-in Python, no extra libraries) |
| `detection/requirements.txt` | Python libraries |
| `detection/models/best.pt` | Trained model (YOLOv8n, 20 epochs, classes `helmet` / `no_helmet`) |
| `detection/violations/` | Saved violation photos and `log.csv` (created automatically, not in git) |

---

## 1. Hardware

| Part | Notes |
|---|---|
| ESP32-CAM (AI-Thinker) | works with OV2640 and GC2145 camera sensors |
| ESP32-CAM-MB USB board **or** FTDI USB-to-TTL programmer | to upload the code |
| 1-channel 5 V relay module | drives a siren, lamp or buzzer |
| 5 V, 2 A power supply | weak power causes resets and "brownout" errors |
| Jumper wires | |
| Laptop with Windows **Mobile Hotspot** | the ESP32-CAM connects to the laptop's hotspot |

### Relay wiring

| Relay module | ESP32-CAM |
|---|---|
| VCC | 5V |
| GND | GND |
| IN | **GPIO 13** |

The device being switched (siren, lamp, buzzer) goes on the relay's **COM** and **NO** contacts, in
series with its own power supply.

> Most relay modules switch ON with a LOW signal. If yours is the other way round, change
> `#define RELAY_ON_LEVEL LOW` to `HIGH` in the `.ino` file.
> Do **not** use GPIO 12. It is a boot pin and can stop the board from starting.

### Upload wiring with an FTDI programmer (skip this if you use the ESP32-CAM-MB board)

| FTDI | ESP32-CAM |
|---|---|
| 5V | 5V |
| GND | GND |
| TX | U0R |
| RX | U0T |
| — | **GPIO 0 → GND** (only while uploading) |

---

## 2. Network setup

The camera uses a **fixed IP address: `192.168.137.100`**, which is in the range of the Windows Mobile Hotspot.

1. On the laptop, open **Settings → Network & internet → Mobile hotspot**.
2. Set a network name and password, and turn the hotspot **On**.
3. Put the same name and password in the `.ino` file (next step).

The laptop is `192.168.137.1` on this network, and `detect.py` connects to the camera at
`192.168.137.100` straight away. If the camera is not found there, it scans the network for it.

---

## 3. Upload the ESP32-CAM firmware

1. Install the **Arduino IDE**.
2. **File → Preferences → Additional Boards Manager URLs**, add:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
3. **Tools → Board → Boards Manager**, search for **esp32** (by Espressif) and install it.
4. Open `esp32_cam/esp32_cam_stream/esp32_cam_stream.ino`.
5. Change these two lines to your hotspot name and password:
   ```cpp
   const char* WIFI_SSID     = "YOUR_WIFI_NAME";
   const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
   ```
6. **Tools** settings:
   - Board: **AI Thinker ESP32-CAM**
   - Partition Scheme: **Huge APP (3MB No OTA/1MB SPIFFS)**
   - Port: your COM port
7. Click **Upload**. With an FTDI programmer, connect GPIO 0 to GND first, and press RESET if the upload waits on "Connecting....".
8. After uploading, remove the GPIO 0 wire (FTDI only), open **Serial Monitor at 115200** and press **RESET**.
   The relay clicks once when the camera is ready, and you will see:
   ```
   Stream: http://192.168.137.100:81/stream
   Relay : http://192.168.137.100/relay?ms=3000
   ```
9. **Close the Serial Monitor** before running the project.

### Camera endpoints

| URL | What it does |
|---|---|
| `http://192.168.137.100:81/stream` | live MJPEG video (only **one** viewer at a time) |
| `http://192.168.137.100/relay?ms=3000` | relay ON for 3 seconds (max 30 s) |
| `http://192.168.137.100/relay?state=off` | relay OFF now |
| `http://192.168.137.100/buzzer?ms=3000` | same as `/relay` (used by `detect.py`) |
| `http://192.168.137.100/status` | JSON: signal strength, uptime, FPS, relay state |

---

## 4. Train the model on Google Colab

A trained model is already included at `detection/models/best.pt`. To train it yourself:

1. Download the dataset from Kaggle (see section 7) and upload the zip to your **Google Drive**
   in a folder named **`HelmetDetection`**.
2. Open [colab.research.google.com](https://colab.research.google.com), then **File → Upload notebook**, and choose
   `colab/helmet_training.ipynb`.
3. **Runtime → Change runtime type → T4 GPU**.
4. **Runtime → Run all**. Allow Google Drive access when Colab asks.
5. Training runs for 20 epochs and takes about 8–10 minutes. At the end, the notebook shows the accuracy graphs and test results, then downloads **`best.pt`**.
6. Copy `best.pt` to **`detection/models/best.pt`**.

What the notebook does:
- converts the Pascal VOC XML labels to YOLO format (`helmet` = 0, `no_helmet` = 1)
- splits the data into 80% train, 15% validation and 5% test
- copies training images that contain a no-helmet rider once more, because that class has fewer examples
- trains **YOLOv8n** (transfer learning from COCO weights) with augmentation
- reports **mAP, precision and recall** and shows a confusion matrix plus sample predictions

---

## 5. Run the project

Install **Python 3.10 or newer** (tick "Add python.exe to PATH").

### Easy way: double-click

1. Turn on the laptop **Mobile Hotspot** and power the ESP32-CAM.
2. Double-click **`Start_Helmet_Detection.bat`**.

The first run creates a virtual environment (`.venv`) and installs the libraries, which takes a few minutes.
After that it starts straight away, finds the camera and opens the dashboard in the browser.

### Manual way

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r detection\requirements.txt
.venv\Scripts\python.exe detection\detect.py --open-browser
```

Test without the ESP32-CAM (laptop webcam or a video file):

```powershell
.venv\Scripts\python.exe detection\detect.py --source 0
.venv\Scripts\python.exe detection\detect.py --source my_test_video.mp4
```

**Keys in the video window:** `q` quits, `s` saves a snapshot, `b` tests the relay

### Web dashboard
Open **http://localhost:8000**. A phone on the same hotspot can use `http://192.168.137.1:8000`. The page shows:
- the large live detection video with boxes (click it for full screen), the camera status and FPS
- the number of riders with and without a helmet, plus a flashing "NO HELMET DETECTED!" banner
- a button to test the relay
- the latest violation photos

The ESP32-CAM can send only **one** video stream at a time. Let only `detect.py` connect to it, and watch
from the dashboard, which can be opened in any number of browsers. Only one copy of the program can run;
a second copy stops with "Helmet Detection is ALREADY RUNNING".

### Share the dashboard on the internet (free)
Anyone, anywhere, can watch the live dashboard through a free **Cloudflare quick tunnel**
(no account or card needed):

1. Install once: `winget install Cloudflare.cloudflared`
2. Start the project with `Start_Helmet_Detection.bat`.
3. Double-click **`Start_Public_Link.bat`** and share the `https://….trycloudflare.com` link it prints.

The laptop must stay on and running. The link changes every time you start it. Visitors through the
link can watch, but only devices on the local network can switch the relay.

### Cloud version: permanent link, no laptop (Render free plan)

```
ESP32-CAM ──(phone hotspot)──► https://<app>.onrender.com/api/frame
   ▲                              runs the model (ONNX), saves violations,
   └── {"relay": 1} ◄──────────── hosts the same dashboard
```

Relay in the cloud version (decided by the server, the dashboard shows it live), like a bike
ignition lock: **ON** after 2 photos in a row show a rider **with** a helmet; **OFF** as soon as a
rider without a helmet is seen, or when no helmet was seen for 5 s. Riders without a helmet are
still shown as violations and one photo is saved per rider. Render environment variables:
`RELAY_MODE` (`helmet` = this behaviour, `no_helmet` = relay ON for a rider without a helmet, like an alarm),
`CONFIRM_FRAMES`, `OFF_FRAMES`, `HOLD_SECONDS`.

| File | What it is |
|---|---|
| `render.yaml` | Render blueprint (free plan) |
| `cloud_server/app.py` | Cloud server: receives photos, detects, replies with the relay command |
| `cloud_server/best.onnx` | The same model in ONNX format (no PyTorch needed, fits in 512 MB) |
| `esp32_cam/esp32_cam_cloud/esp32_cam_cloud.ino` | ESP32-CAM firmware that sends photos to the cloud |

1. Sign up free at **render.com** with your GitHub account (no card needed).
2. **New → Blueprint**, choose this repository, click **Apply**. The first build takes a few minutes.
3. Open the service → **Environment** and copy the value of **`DEVICE_KEY`**.
4. In `esp32_cam_cloud.ino`, fill in the hotspot name and password, `SERVER_URL`
   (`https://<your-app>.onrender.com/api/frame`) and `DEVICE_KEY`, then upload it.
5. Open `https://<your-app>.onrender.com`. The **Test relay** button asks for the `DEVICE_KEY` as password.

Limits of the free plan: about 1 photo every 1–4 seconds, violation photos are deleted when the
service restarts, and after 15 minutes without photos or visitors it sleeps (it wakes in about a minute).

### What happens
- Green box: **helmet**. Red box: **NO HELMET**.
- If a no-helmet rider is seen in **3 frames in a row**, the program:
  - switches the **relay** ON for 3 s
  - saves the photo to `detection/violations/violation_<date>_<time>.jpg`
  - adds a row to `detection/violations/log.csv` (date, time, number of riders, confidence, photo name)
- Alerts have a **5 second cooldown**, so one rider does not create dozens of photos.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--ip` | auto | camera IP (default: try `192.168.137.100`, then scan) |
| `--source` | — | webcam number or video file instead of the ESP32-CAM |
| `--conf` | 0.45 | minimum confidence for a detection |
| `--confirm-frames` | 3 | frames in a row needed before an alert |
| `--cooldown` | 5 | seconds between alerts |
| `--buzz-ms` | 3000 | relay ON time in milliseconds |
| `--display-width` | 960 | size of the video window |
| `--web-port` | 8000 | dashboard port |
| `--no-web` | — | turn the dashboard off |
| `--no-window` | — | no video window (dashboard only) |
| `--open-browser` | — | open the dashboard automatically |

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `Camera init failed` | Check the camera ribbon cable. Use a 5 V 2 A supply. |
| `Brownout detector was triggered` | Weak power. Use a better USB cable or power supply. |
| Upload stuck on "Connecting..." | GPIO 0 must be connected to GND (FTDI), then press RESET. |
| "Cannot open http://192.168.137.100:81/stream" | Another program (a browser tab, a second copy) is using the stream. Close it, or press RESET on the camera. |
| Camera not found | Check the hotspot is on and the name/password in the `.ino` match. |
| Video is upside down or mirrored | In the `.ino` file, set `set_vflip(s, 1)` / `set_hmirror(s, 1)`. |
| Relay does not click | Check the GPIO 13 wiring. Open `http://192.168.137.100/relay?ms=1000` in a browser to test. |
| Too many false alarms | Increase `--conf` (for example 0.55) or `--confirm-frames` (for example 5). |
| Misses riders without helmets | Lower `--conf` (for example 0.3). The model was trained on riders seen from 2–10 m, so very close faces work less well. |

---

## 7. Dataset credit

Kaggle: *Helmet Detection* by andrewmvd. https://www.kaggle.com/datasets/andrewmvd/helmet-detection
(764 images, Pascal VOC annotations, classes *With Helmet* / *Without Helmet*). The dataset is not included
in this repository; check the dataset page for its license and cite it in your report.

## 8. Ideas for improvement

- Add 100–300 photos taken with your own ESP32-CAM to the training data, for better accuracy on its image quality.
- Add a number plate detection class to identify the bike.
- Send alerts to a phone (Telegram bot).
