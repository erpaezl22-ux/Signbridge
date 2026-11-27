// Prueba 2: camara de la XIAO ESP32S3 Sense por Wi-Fi.
//   http://IP/          -> vista en vivo para encuadrar la mano
//   http://IP/capture   -> una foto JPEG (la usa capture_dataset.py)
// Board: XIAO_ESP32S3 | PSRAM: OPI PSRAM | USB CDC On Boot: Enabled

#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"

// ---- EDITA ESTOS DOS DATOS (red de 2.4 GHz, p. ej. el hotspot del celular) ----
const char* WIFI_SSID = "TU_RED_WIFI";
const char* WIFI_PASS = "TU_CLAVE";

// ---- Pines de la camara en la XIAO ESP32S3 Sense ----
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  10
#define SIOD_GPIO_NUM  40
#define SIOC_GPIO_NUM  39
#define Y9_GPIO_NUM    48
#define Y8_GPIO_NUM    11
#define Y7_GPIO_NUM    12
#define Y6_GPIO_NUM    14
#define Y5_GPIO_NUM    16
#define Y4_GPIO_NUM    18
#define Y3_GPIO_NUM    17
#define Y2_GPIO_NUM    15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM  47
#define PCLK_GPIO_NUM  13

httpd_handle_t server = NULL;

const char INDEX_HTML[] = R"rawliteral(
<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SignBridge cam</title></head>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center">
<p>Vista en vivo (encuadra la mano)</p>
<img id="i" style="width:100%;max-width:640px">
<script>
function r(){var x=new Image();
x.onload=function(){document.getElementById('i').src=x.src;setTimeout(r,150)};
x.onerror=function(){setTimeout(r,1000)};
x.src='/capture?t='+Date.now();}
r();
</script></body></html>
)rawliteral";

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Fallo al capturar");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  esp_err_t res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return res;
}

void startServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  httpd_uri_t index_uri   = {"/",        HTTP_GET, index_handler,   NULL};
  httpd_uri_t capture_uri = {"/capture", HTTP_GET, capture_handler, NULL};
  if (httpd_start(&server, &config) == ESP_OK) {
    httpd_register_uri_handler(server, &index_uri);
    httpd_register_uri_handler(server, &capture_uri);
  }
}

void setup() {
  Serial.begin(115200);
  delay(2000);  // da tiempo a abrir el Monitor Serie
  Serial.println("\nIniciando camara...");

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk  = XCLK_GPIO_NUM;
  config.pin_pclk  = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href  = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn  = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_VGA;   // 640x480
  config.jpeg_quality = 12;              // 10 = mejor calidad, 63 = peor
  config.fb_count     = 2;
  config.fb_location  = CAMERA_FB_IN_PSRAM;
  config.grab_mode    = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("ERROR de camara 0x%x\n", err);
    Serial.println("Revisa: cinta de la camara bien puesta, expansion Sense enganchada, PSRAM = OPI PSRAM.");
    return;
  }
  sensor_t *s = esp_camera_sensor_get();
  Serial.printf("Sensor detectado, PID = 0x%x\n", s->id.PID);
  if (s->id.PID == OV3660_PID) {
    s->set_vflip(s, 1);        // el OV3660 suele salir al reves
    s->set_brightness(s, 1);
    s->set_saturation(s, -2);
  }

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Conectando a Wi-Fi");
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\nNo conecto. Revisa nombre/clave y que la red sea de 2.4 GHz.");
    return;
  }
  WiFi.setSleep(false);  // menos latencia
  startServer();
  Serial.println("\nListo. Abre en el navegador:");
  Serial.print("  http://");
  Serial.println(WiFi.localIP());
}

void loop() {
  delay(10000);
}
