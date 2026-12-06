/*
 * Helmet Detection - ESP32-CAM (AI-Thinker) with RELAY output
 *
 * Fixed address : 192.168.137.100  (laptop "Mobile hotspot" network)
 *   Video  : http://192.168.137.100:81/stream
 *   Relay  : http://192.168.137.100/relay?ms=3000   (ON for 3 s)
 *            http://192.168.137.100/relay?state=off
 *            (/buzzer?ms=... does the same, used by detect.py)
 *   Status : http://192.168.137.100/status
 *
 * Arduino IDE: Board "AI Thinker ESP32-CAM",
 *              Partition Scheme "Huge APP (3MB No OTA/1MB SPIFFS)"
 */

#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"
#include "img_converters.h"

// ===================== CHANGE THESE =====================
const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

IPAddress CAM_IP (192, 168, 137, 100);   // fixed camera address
IPAddress GATEWAY(192, 168, 137, 1);     // laptop hotspot address
IPAddress SUBNET (255, 255, 255, 0);
// ========================================================

#define RELAY_PIN       13     // relay module IN pin (do NOT use GPIO 12)
#define RELAY_ON_LEVEL  LOW    // most relay modules switch ON with LOW.
                               // If the relay is ON all the time and turns OFF
                               // on an alert, change this to HIGH.
#define JPEG_QUALITY    60     // 0-100: lower = faster video, higher = sharper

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

#define BOUNDARY "frame"
static const char* STREAM_TYPE       = "multipart/x-mixed-replace;boundary=" BOUNDARY;
static const char* STREAM_SEP        = "\r\n--" BOUNDARY "\r\n";
static const char* STREAM_HEAD       = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";
static const char* STREAM_HEAD_NOLEN = "Content-Type: image/jpeg\r\n\r\n";

volatile bool          relayOn    = false;
volatile unsigned long relayOffAt = 0;
volatile uint32_t      framesSent = 0;      // for the FPS counter
float                  streamFps  = 0;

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
  c.frame_size   = FRAMESIZE_HQVGA;         // 240x176 fast (FRAMESIZE_QVGA = 320x240 sharper)
  c.jpeg_quality = 12;
  c.fb_count     = psramFound() ? 2 : 1;    // 2 buffers: capture while encoding
  c.fb_location  = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode    = CAMERA_GRAB_LATEST;      // always the newest frame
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

// JPEG is sent in pieces WHILE it is made, through one fixed 8 KB buffer
// (no new memory per frame, so the ESP32 does not slow down over time).
static uint8_t      outBuf[8192];
static size_t       outLen = 0;
static httpd_req_t* outReq = NULL;
static bool         outOk  = true;

static void flushOut() {
  if (outLen && outOk) {
    outOk = (httpd_resp_send_chunk(outReq, (const char*)outBuf, outLen) == ESP_OK);
  }
  outLen = 0;
}

static size_t jpgWrite(void* arg, size_t index, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  size_t left = len;
  while (left && outOk) {
    size_t n = sizeof(outBuf) - outLen;
    if (n > left) n = left;
    memcpy(outBuf + outLen, p, n);
    outLen += n; p += n; left -= n;
    if (outLen == sizeof(outBuf)) flushOut();
  }
  return outOk ? len : 0;
}

// ---------------------------------------------------------------- relay
void relayStart(unsigned long ms) {
  if (ms > 30000) ms = 30000;               // safety: max 30 s
  digitalWrite(RELAY_PIN, RELAY_ON_LEVEL);
  relayOn    = true;
  relayOffAt = millis() + ms;
}

void relayStop() {
  digitalWrite(RELAY_PIN, !RELAY_ON_LEVEL);
  relayOn = false;
}

// ---------------------------------------------------------------- web
esp_err_t streamHandler(httpd_req_t* req) {
  char head[64];
  httpd_resp_set_type(req, STREAM_TYPE);
  outReq = req;
  int fails = 0;
  while (true) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {                                 // camera busy: try again
      if (++fails > 50) return ESP_FAIL;
      delay(20);
      continue;
    }
    fails = 0;
    outOk = (httpd_resp_send_chunk(req, STREAM_SEP, strlen(STREAM_SEP)) == ESP_OK);
    if (fb->format == PIXFORMAT_JPEG) {        // hardware JPEG (OV2640)
      size_t hlen = snprintf(head, sizeof(head), STREAM_HEAD, fb->len);
      if (outOk) outOk = (httpd_resp_send_chunk(req, head, hlen) == ESP_OK);
      if (outOk) outOk = (httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len) == ESP_OK);
    } else {                                   // software JPEG (GC2145)
      if (outOk) outOk = (httpd_resp_send_chunk(req, STREAM_HEAD_NOLEN, strlen(STREAM_HEAD_NOLEN)) == ESP_OK);
      outLen = 0;
      if (outOk && !frame2jpg_cb(fb, JPEG_QUALITY, jpgWrite, NULL)) outOk = false;
      flushOut();
    }
    esp_camera_fb_return(fb);
    if (!outOk) return ESP_FAIL;               // laptop disconnected
    framesSent++;
  }
}

esp_err_t relayHandler(httpd_req_t* req) {
  char q[48] = {0}, v[12] = {0};
  unsigned long ms = 3000;
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) {
    if (httpd_query_key_value(q, "state", v, sizeof(v)) == ESP_OK && strcmp(v, "off") == 0) {
      relayStop();
      return httpd_resp_sendstr(req, "{\"relay\":\"off\"}");
    }
    if (httpd_query_key_value(q, "ms", v, sizeof(v)) == ESP_OK) ms = strtoul(v, NULL, 10);
  }
  relayStart(ms);
  return httpd_resp_sendstr(req, "{\"relay\":\"on\"}");
}

esp_err_t statusHandler(httpd_req_t* req) {
  char json[192];
  snprintf(json, sizeof(json),
           "{\"device\":\"helmet-cam\",\"rssi\":%d,\"uptime_s\":%lu,\"fps\":%.1f,"
           "\"relay\":%s,\"free_heap\":%u}",
           WiFi.RSSI(), millis() / 1000, streamFps,
           relayOn ? "true" : "false", (unsigned)ESP.getFreeHeap());
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_sendstr(req, json);
}

void startServers() {
  httpd_handle_t ctrl = NULL, stream = NULL;
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();

  // port 80: relay + status (separate, so the video never blocks the relay)
  httpd_uri_t relay  = { "/relay",  HTTP_GET, relayHandler,  NULL };
  httpd_uri_t buzzer = { "/buzzer", HTTP_GET, relayHandler,  NULL };  // same, for detect.py
  httpd_uri_t status = { "/status", HTTP_GET, statusHandler, NULL };
  if (httpd_start(&ctrl, &cfg) == ESP_OK) {
    httpd_register_uri_handler(ctrl, &relay);
    httpd_register_uri_handler(ctrl, &buzzer);
    httpd_register_uri_handler(ctrl, &status);
  }

  // port 81: video
  cfg.server_port       = 81;
  cfg.ctrl_port         = 32769;
  cfg.send_wait_timeout = 3;       // drop a dead laptop connection quickly
  cfg.lru_purge_enable  = true;
  httpd_uri_t video = { "/stream", HTTP_GET, streamHandler, NULL };
  if (httpd_start(&stream, &cfg) == ESP_OK) {
    httpd_register_uri_handler(stream, &video);
  }
}

// ---------------------------------------------------------------- main
void setup() {
  // relay OFF before anything else, so it does not click at power-on
  digitalWrite(RELAY_PIN, !RELAY_ON_LEVEL);
  pinMode(RELAY_PIN, OUTPUT);
  relayStop();

  Serial.begin(115200);

  if (!initCamera()) {
    delay(3000);
    ESP.restart();
  }

  WiFi.mode(WIFI_STA);
  WiFi.config(CAM_IP, GATEWAY, SUBNET, GATEWAY);
  WiFi.setSleep(false);                    // faster, smoother video
  WiFi.setTxPower(WIFI_POWER_19_5dBm);     // strongest WiFi signal
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    if (millis() - start > 20000) ESP.restart();
  }

  startServers();
  relayStart(300);                         // short click = ready

  Serial.println("\nReady!");
  Serial.print("Video : http://"); Serial.print(WiFi.localIP()); Serial.println(":81/stream");
  Serial.print("Relay : http://"); Serial.print(WiFi.localIP()); Serial.println("/relay?ms=3000");
}

void loop() {
  if (relayOn && (long)(millis() - relayOffAt) >= 0) relayStop();

  // every 5 s: video FPS and free memory in Serial Monitor
  static unsigned long lastReport = 0;
  static uint32_t lastFrames = 0;
  if (millis() - lastReport >= 5000) {
    uint32_t f = framesSent;
    streamFps = (f - lastFrames) * 1000.0f / (millis() - lastReport);
    lastFrames = f;
    lastReport = millis();
    Serial.printf("FPS %.1f | free heap %u | WiFi %d dBm\n",
                  streamFps, (unsigned)ESP.getFreeHeap(), WiFi.RSSI());
  }

  if (WiFi.status() != WL_CONNECTED) {
    WiFi.reconnect();
    delay(2000);
  }
  delay(10);
}