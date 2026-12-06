/*
 * Helmet Detection - ESP32-CAM (AI-Thinker) CLOUD version, with RELAY output
 *
 * No laptop needed. The camera joins a phone hotspot (or any WiFi with
 * internet) and sends each photo to the cloud server (Render).
 *   Rider WITHOUT helmet -> relay ON  (stays ON while no helmet is seen)
 *   Rider WITH helmet    -> relay OFF
 *   Nobody in view       -> relay OFF
 *
 * Arduino IDE: Board "AI Thinker ESP32-CAM",
 *              Partition Scheme "Huge APP (3MB No OTA/1MB SPIFFS)"
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include "img_converters.h"

// ===================== CHANGE THESE =====================
const char* WIFI_SSID     = "YOUR_HOTSPOT_NAME";
const char* WIFI_PASSWORD = "YOUR_HOTSPOT_PASSWORD";

// Your Render address + /api/frame
const char* SERVER_URL    = "https://helmet-detection-gc21.onrender.com/api/frame";
// Same text as DEVICE_KEY in Render (Environment tab)
const char* DEVICE_KEY    = "YOUR_DEVICE_KEY";
// ========================================================

#define RELAY_PIN       13     // relay module IN pin (do NOT use GPIO 12)
#define RELAY_ON_LEVEL  LOW    // most relay modules switch ON with LOW
#define JPEG_QUALITY    70     // 0-100
#define FLASH_LED_PIN    4     // big white LED: kept OFF
#define CONFIRM_PHOTOS   2     // "no helmet" in this many photos in a row -> relay ON
                               // (1 = faster but more false alarms)

// AI-Thinker camera pins
#define PWDN_GPIO_NUM  32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM   0
#define SIOD_GPIO_NUM  26
#define SIOC_GPIO_NUM  27
#define Y9_GPIO_NUM    35
#define Y8_GPIO_NUM    34
#define Y7_GPIO_NUM    39
#define Y6_GPIO_NUM    36
#define Y5_GPIO_NUM    21
#define Y4_GPIO_NUM    19
#define Y3_GPIO_NUM    18
#define Y2_GPIO_NUM     5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM  23
#define PCLK_GPIO_NUM  22

bool          relayOn    = false;
unsigned long pulseUntil = 0;    // only for the dashboard "Test relay" button
int           noStreak   = 0;    // photos in a row with a rider without helmet
uint32_t      framesSent = 0;

WiFiClientSecure tls;
HTTPClient       http;

// ---------------------------------------------------------------- camera
esp_err_t startCamera(pixformat_t format) {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM;  c.pin_d1 = Y3_GPIO_NUM;
  c.pin_d2 = Y4_GPIO_NUM;  c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM;  c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM;  c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk  = XCLK_GPIO_NUM;  c.pin_pclk  = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href  = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn  = PWDN_GPIO_NUM;  c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = format;
  c.frame_size   = FRAMESIZE_QVGA;          // 320x240: clear enough for the model, small upload
  c.jpeg_quality = 12;
  c.fb_count     = psramFound() ? 2 : 1;
  c.fb_location  = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode    = CAMERA_GRAB_LATEST;      // always the newest photo
  return esp_camera_init(&c);
}

bool initCamera() {
  // OV2640 has hardware JPEG; GC2145 and similar need YUV422 + software JPEG
  if (startCamera(PIXFORMAT_JPEG) == ESP_OK) return true;
  esp_camera_deinit();
  delay(100);
  if (startCamera(PIXFORMAT_YUV422) == ESP_OK) return true;
  Serial.println("Camera init failed - check the camera ribbon cable");
  return false;
}

// Software JPEG goes into ONE buffer made at start-up (no new memory per photo)
#define JPG_BUF_SIZE (64 * 1024)
static uint8_t* jpgBuf = NULL;
static size_t   jpgLen = 0;

static size_t jpgWrite(void* arg, size_t index, const void* data, size_t len) {
  if (jpgLen + len > JPG_BUF_SIZE) return 0;   // too big: drop this photo
  memcpy(jpgBuf + jpgLen, data, len);
  jpgLen += len;
  return len;
}

// ---------------------------------------------------------------- relay
void relaySet(bool on) {
  if (on != relayOn) Serial.println(on ? "Relay ON  (no helmet)" : "Relay OFF");
  digitalWrite(RELAY_PIN, on ? RELAY_ON_LEVEL : !RELAY_ON_LEVEL);
  relayOn    = on;
  pulseUntil = 0;
}

void relayPulse(unsigned long ms) {           // short ON, then OFF by itself
  if (ms > 30000) ms = 30000;
  relaySet(true);
  pulseUntil = millis() + ms;
}

// ---------------------------------------------------------------- cloud
long jsonInt(const String& body, const char* key) {   // reads "key": 123 from the reply
  int i = body.indexOf(key);
  return i < 0 ? 0 : body.substring(i + strlen(key)).toInt();
}

// Sends one photo. Returns the HTTP code and what the server saw.
int sendPhoto(const uint8_t* buf, size_t len, long& relayMs, long& noHelmet, long& helmet) {
  relayMs = noHelmet = helmet = 0;
  if (!http.begin(tls, SERVER_URL)) return -1;
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device-Key", DEVICE_KEY);
  int code = http.POST((uint8_t*)buf, len);
  if (code == 200) {
    String body = http.getString();  // {"relay_ms": 0, "no_helmet": 1, "helmet": 0}
    relayMs  = jsonInt(body, "\"relay_ms\":");
    noHelmet = jsonInt(body, "\"no_helmet\":");
    helmet   = jsonInt(body, "\"helmet\":");
  }
  http.end();                                  // connection is kept open (setReuse)
  return code;
}

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setTxPower(WIFI_POWER_19_5dBm);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    if (millis() - start > 20000) ESP.restart();
  }
  Serial.print("\nWiFi OK, IP "); Serial.println(WiFi.localIP());
}

// ---------------------------------------------------------------- main
void setup() {
  digitalWrite(RELAY_PIN, !RELAY_ON_LEVEL);    // relay OFF before anything else
  pinMode(RELAY_PIN, OUTPUT);
  relaySet(false);
  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);

  Serial.begin(115200);

  jpgBuf = (uint8_t*)(psramFound() ? ps_malloc(JPG_BUF_SIZE) : malloc(JPG_BUF_SIZE));
  if (!jpgBuf || !initCamera()) {
    delay(3000);
    ESP.restart();
  }

  connectWiFi();
  tls.setInsecure();                           // HTTPS without checking the certificate
  http.setReuse(true);                         // keep one connection open: much faster
  http.setTimeout(15000);

  relayPulse(300);                             // short click = ready
  Serial.print("Sending photos to "); Serial.println(SERVER_URL);
}

void loop() {
  if (pulseUntil && (long)(millis() - pulseUntil) >= 0) relaySet(false);

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi lost, reconnecting...");
    WiFi.reconnect();
    delay(2000);
    return;
  }

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { delay(20); return; }

  const uint8_t* data;
  size_t len;
  if (fb->format == PIXFORMAT_JPEG) {          // hardware JPEG (OV2640)
    data = fb->buf; len = fb->len;
  } else {                                     // software JPEG (GC2145)
    jpgLen = 0;
    if (!frame2jpg_cb(fb, JPEG_QUALITY, jpgWrite, NULL)) jpgLen = 0;
    data = jpgBuf; len = jpgLen;
  }

  long relayMs, noHelmet, helmet;
  int code = len ? sendPhoto(data, len, relayMs, noHelmet, helmet) : -2;
  esp_camera_fb_return(fb);

  if (code == 200) {
    framesSent++;
    noStreak = noHelmet > 0 ? noStreak + 1 : 0;
    if (noStreak >= CONFIRM_PHOTOS) {
      relaySet(true);                          // rider without helmet: ON (and stays ON)
    } else if (relayMs > 0 && noHelmet == 0) {
      relayPulse(relayMs);                     // "Test relay" button on the dashboard
    } else if (!pulseUntil) {
      relaySet(false);                         // helmet seen, or nobody: OFF
    }
  } else {
    // 401 = wrong DEVICE_KEY, 502/503 = server waking up, <0 = no connection
    Serial.printf("Upload failed (code %d), retrying in 3 s\n", code);
    noStreak = 0;
    relaySet(false);                           // no answer from the server: OFF
    delay(3000);
  }

  // every 5 s: photos per second in Serial Monitor
  static unsigned long lastReport = 0;
  static uint32_t lastFrames = 0;
  if (millis() - lastReport >= 5000) {
    Serial.printf("FPS %.1f | WiFi %d dBm | free heap %u\n",
                  (framesSent - lastFrames) * 1000.0f / (millis() - lastReport),
                  WiFi.RSSI(), (unsigned)ESP.getFreeHeap());
    lastFrames = framesSent;
    lastReport = millis();
  }
}
