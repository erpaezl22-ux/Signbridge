// ============================================================================
//  SignBridge - reconocimiento EMBEBIDO del alfabeto manual de la LSC
//  (las 21 letras estaticas: sin G, H, J, N con tilde, S, Z, que llevan movimiento)
//
//  Camara -> cuadrado central reducido a 96x96 (igual que en el entrenamiento)
//  -> red INT8 con TensorFlow Lite Micro -> ventana de votacion -> palabra en la OLED.
//  Enter (desde la app o el Monitor Serie) o el boton BOOT registran la palabra: dictado.
//  BH1750: aviso de POCA / MUCHA luz.  INA219 (opcional): tension, corriente y potencia.
//
//  Placa: XIAO_ESP32S3 | Tools -> PSRAM: "OPI PSRAM" | USB CDC On Boot: "Enabled"
//  Librerias: Chirale_TensorFlowLite, U8g2, Adafruit INA219 (+ Adafruit BusIO)
//  El modelo vive en model_data.h + modelo_info.h (los genera ml/entrenar.py).
//  Los ajustes estan en config.h.
//
//  Comandos por el puerto serie (115200). En el Monitor Serie elige "Nueva linea":
//    Enter (linea vacia) = registrar palabra    <  = borrar ultima letra    x = borrar palabra
//    p = pausa/sigue     v = enviar imagen 96x96     i = info del modelo     t = autotest
//    r = girar la imagen 90 grados   m = espejo   z = orientacion de config.h  (se guardan en la placa)
//    h = video HD en vivo para la app (hay que repetirlo cada ~2 s)   o = video 96x96   f = parar video
//    #L|conf|ok|palabra|votos|votosMin|dictado  = lo que reconoce el PC (la app lo manda ~10 veces/s).
//         Mientras llegue, la placa NO usa su modelo: la OLED muestra lo del PC (asi placa y app coinciden).
//         Si deja de llegar 3 s (app cerrada), la placa vuelve a reconocer sola.
// ============================================================================
#include <Wire.h>
#include <U8g2lib.h>
#include <Adafruit_INA219.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "img_converters.h"   // fmt2jpg: JPEG del video en vivo
#include <Preferences.h>       // guarda la orientacion de la camara
#include <stdarg.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "config.h"
#include "model_data.h"     // signbridge_model[], signbridge_model_len
#include "modelo_info.h"    // CLASS_LABELS, N_CLASSES, INPUT_LUT, OUTPUT_SCALE, autotest...
#include "preproceso.h"
#include "palabra.h"

// ---------------- Pines de la camara (XIAO ESP32S3 Sense) ----------------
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
#define PIN_BOOT       0

// ---------------- Salida serie protegida ----------------
// La tarea de video (nucleo 0) y el bucle principal (nucleo 1) escriben al mismo puerto: cada mensaje
// sale completo, sin mezclarse con otro. Para mensajes en varias partes: Sal.tomar() ... Sal.soltar().
class SalidaSerie {
  SemaphoreHandle_t m = nullptr;
 public:
  void iniciar() { if (!m) m = xSemaphoreCreateRecursiveMutex(); }
  void tomar() { if (m) xSemaphoreTakeRecursive(m, portMAX_DELAY); }
  void soltar() { if (m) xSemaphoreGiveRecursive(m); }
  void escribir(const char* t, size_t n) { tomar(); Serial.write((const uint8_t*)t, n); soltar(); }
  void print(const char* t) { escribir(t, strlen(t)); }
  void println(const char* t = "") { tomar(); print(t); Serial.write('\n'); soltar(); }
  int printf(const char* f, ...) __attribute__((format(printf, 2, 3))) {
    char loc[256];
    va_list a;
    va_start(a, f); int n = vsnprintf(loc, sizeof loc, f, a); va_end(a);
    if (n < 0) return n;
    if ((size_t)n < sizeof loc) { escribir(loc, n); return n; }
    char* g = (char*)malloc(n + 1);
    if (!g) return 0;
    va_start(a, f); vsnprintf(g, n + 1, f, a); va_end(a);
    escribir(g, n);
    free(g);
    return n;
  }
};
static SalidaSerie Sal;

// ---------------- Perifericos ----------------
#if OLED_SH1106
U8G2_SH1106_128X64_NONAME_F_HW_I2C oled(OLED_GIRO, U8X8_PIN_NONE);
#else
U8G2_SSD1306_128X64_NONAME_F_HW_I2C oled(OLED_GIRO, U8X8_PIN_NONE);
#endif
Adafruit_INA219 ina;
bool hayOled = false, hayIna = false, hayBh = false, hayCam = false, hayModelo = false, camRgb = false;
uint8_t bhDir = 0x23;

// ---------------- Modelo ----------------
static const int LADO = 96;
static const tflite::Model* modelo = nullptr;
static tflite::MicroInterpreter* interprete = nullptr;
static TfLiteTensor* entrada = nullptr;
static TfLiteTensor* salida = nullptr;
static uint8_t* arena = nullptr;
static bool arenaEnPsram = false;
static int autotestDif = -1;          // -1 = no se hizo
static bool autotestOk = false;

// ---------------- Preprocesado ----------------
static pre::Coefs coefs;
static uint8_t* bufTmp = nullptr;     // lado x 96
static uint8_t* bufGris = nullptr;    // solo si la camara entrega RGB565
static uint8_t img96[LADO * LADO];    // lo que "ve" la red (antes de cuantizar)
static bool hayImagen = false;
static bool vivo = false;             // video 96x96 hacia el PC (lo pide 'o' cada ~2 s)
static uint32_t tVivo = 0;
static volatile bool vivoHD = false;  // video HD (JPEG) hacia el PC: lo pide la app con 'h' cada ~2 s
static volatile uint32_t tVivoHD = 0;
static volatile uint32_t nVideo = 0, msVideo = 0;
static SemaphoreHandle_t mtxCam = nullptr;   // la camara la usan el reconocimiento y el video
static uint8_t img96tmp[LADO * LADO];

// ---------------- Lo que reconoce el PC (modo "placa + PC") ----------------
static uint32_t tPC = 0;
static char pcLetra[8] = "", pcPalabra[24] = "", pcDictado[28] = "";
static int pcConf = 0, pcOk = 0, pcVotos = 0, pcVotosMin = 7;
static char lineaPC[96];
static int nLineaPC = -1;                      // -1 = no se esta leyendo una linea '#'
static inline bool mandaPC() { return tPC != 0 && millis() - tPC < 3000; }

static void copiarCampo(char* dst, size_t n, const char* src) {
  size_t i = 0;
  for (; src && src[i] && i + 1 < n; i++) dst[i] = src[i];
  dst[i] = 0;
}
static void procesarPC(char* t) {               // "A|87|1|HOLA|6|7|ULTIMAS PALABRAS"
  char* campos[7] = {nullptr};
  int k = 0;
  campos[k++] = t;
  for (char* c = t; *c && k < 7; c++) if (*c == '|') { *c = 0; campos[k++] = c + 1; }
  if (k < 4) return;
  copiarCampo(pcLetra, sizeof pcLetra, campos[0]);
  pcConf = atoi(campos[1]);
  pcOk = atoi(campos[2]);
  copiarCampo(pcPalabra, sizeof pcPalabra, campos[3]);
  pcVotos = k > 4 ? atoi(campos[4]) : 0;
  pcVotosMin = k > 5 ? atoi(campos[5]) : 7;
  copiarCampo(pcDictado, sizeof pcDictado, k > 6 ? campos[6] : "");
  tPC = millis();
  if (!tPC) tPC = 1;
}

// ---------------- Orientacion de la camara (girar / espejo, por software) ----------------
static volatile int rotacion = (CAM_ROTACION / 90) & 3;   // 0, 1 (90 horario), 2 (180), 3 (270)
static volatile bool espejo = CAM_ESPEJO_SW;
static Preferences prefs;

// ---------------- Estado del reconocimiento ----------------
Votacion voto;
Dictado<MAX_LETRAS, 6> dictado;
static int ultimaTop = -1;            // clase mas probable del ultimo cuadro
static float ultimaConf = 0;
static bool ultimaValida = false;     // supero UMBRAL_CUADRO y no es NADA
static float msInferencia = 0, msCuadro = 0, ultimoDesvio = 0;
static uint32_t cuadros = 0, erroresCam = 0;
static bool pausa = false;

// ---------------- Sensores ----------------
static float lux = -1;
static int estadoLuz = 1;             // 0 poca, 1 ok, 2 mucha
static const char* const LUZ_TXT[] = {"POCA LUZ", "Luz OK", "MUCHA LUZ"};
static const char* const LUZ_COD[] = {"poca", "ok", "mucha"};
static float inaV = 0, inaMA = 0, inaMW = 0;

// ---------------- Mensajes en pantalla ----------------
static char aviso[24] = "";
static uint32_t avisoHasta = 0;
static void avisar(const char* t, uint32_t ms) {
  strncpy(aviso, t, sizeof(aviso) - 1);
  aviso[sizeof(aviso) - 1] = 0;
  avisoHasta = millis() + ms;
}

// ---------------- Boton BOOT (interrupcion: no se pierde aunque la red este calculando) ----------------
static volatile uint32_t tBajada = 0;
static volatile int eventoBoton = 0;  // 1 = corta, 2 = larga
static void IRAM_ATTR isrBoton() {
  uint32_t t = millis();
  if (digitalRead(PIN_BOOT) == LOW) {
    tBajada = t ? t : 1;
  } else if (tBajada) {
    uint32_t d = t - tBajada;
    tBajada = 0;
    if (d >= 40) eventoBoton = (d >= PULSACION_LARGA_MS) ? 2 : 1;
  }
}

// ============================================================================
//  Utilidades
// ============================================================================
static bool esNada(int c) {
  if (c < 0) return true;
  const char* l = CLASS_LABELS[c];
  return strcmp(l, "NADA") == 0 || strcmp(l, "_") == 0;
}

static bool existeI2C(uint8_t dir) {
  Wire.beginTransmission(dir);
  return Wire.endTransmission() == 0;
}

// ============================================================================
//  Camara
// ============================================================================
static bool iniciarCamara(pixformat_t formato) {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = formato;
  c.frame_size = FRAMESIZE_QVGA;        // 320x240; luego se toma el cuadrado central de 240x240
  c.jpeg_quality = 12;
  bool ps = psramFound();
  c.fb_count = ps ? 2 : 1;
  c.fb_location = ps ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode = ps ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;   // siempre el cuadro mas reciente
  if (esp_camera_init(&c) != ESP_OK) return false;
  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, CAM_VOLTEO_V);
    s->set_hmirror(s, CAM_ESPEJO_H);
#define AJUSTE(f, v) if (s->f) s->f(s, v)            // no todos los sensores traen todas las funciones
    AJUSTE(set_lenc, 1);                // correccion de lente: bordes menos oscuros
    AJUSTE(set_bpc, 1);                 // pixeles muertos (negros)
    AJUSTE(set_wpc, 1);                 // pixeles muertos (blancos)
    AJUSTE(set_raw_gma, 1);             // gamma
    AJUSTE(set_gain_ctrl, 1);           // ganancia automatica
    AJUSTE(set_exposure_ctrl, 1);       // exposicion automatica
    AJUSTE(set_aec2, CAM_AEC_NOCHE);    // exposicion "nocturna": mejor con poca luz, algo mas lenta
    if (CAM_BRILLO) AJUSTE(set_brightness, CAM_BRILLO);
    if (CAM_CONTRASTE) AJUSTE(set_contrast, CAM_CONTRASTE);
    if (CAM_NITIDEZ) AJUSTE(set_sharpness, CAM_NITIDEZ);
    if (CAM_NIVEL_AE) AJUSTE(set_ae_level, CAM_NIVEL_AE);
#undef AJUSTE
  }
  return true;
}

// Convierte RGB565 a gris con la misma formula que Pillow (convert("L"))
static void rgb565AGris(const uint8_t* src, int n, uint8_t* dst) {
  for (int i = 0; i < n; i++) {
    uint16_t p = ((uint16_t)src[2 * i] << 8) | src[2 * i + 1];
    uint32_t r = ((p >> 11) & 0x1F) * 255 / 31, g = ((p >> 5) & 0x3F) * 255 / 63, b = (p & 0x1F) * 255 / 31;
    dst[i] = (uint8_t)((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16);
  }
}

// ============================================================================
//  Modelo
// ============================================================================
static bool iniciarModelo() {
  size_t bytes = (size_t)ARENA_KB * 1024;
  arena = (uint8_t*)heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!arena && psramFound()) {
    arena = (uint8_t*)heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    arenaEnPsram = arena != nullptr;
  }
  if (!arena) { Sal.println("ERROR: sin memoria para el arena (baja ARENA_KB)"); return false; }

  modelo = tflite::GetModel(signbridge_model);
  if (modelo->version() != TFLITE_SCHEMA_VERSION) { Sal.println("ERROR: version de esquema del modelo"); return false; }

  static tflite::MicroMutableOpResolver<16> ops;
  ops.AddConv2D(); ops.AddDepthwiseConv2D(); ops.AddFullyConnected(); ops.AddMean();
  ops.AddSoftmax(); ops.AddReshape(); ops.AddRelu(); ops.AddRelu6();
  ops.AddAdd(); ops.AddMul(); ops.AddPad(); ops.AddAveragePool2D();
  ops.AddMaxPool2D(); ops.AddQuantize(); ops.AddDequantize(); ops.AddConcatenation();

  static tflite::MicroInterpreter interp(modelo, ops, arena, bytes);
  interprete = &interp;
  if (interprete->AllocateTensors() != kTfLiteOk) { Sal.println("ERROR: AllocateTensors (sube ARENA_KB)"); return false; }
  entrada = interprete->input(0);
  salida = interprete->output(0);
  if (entrada->type != kTfLiteInt8 || entrada->bytes != (size_t)(LADO * LADO) || salida->bytes != (size_t)N_CLASSES) {
    Sal.printf("ERROR: el modelo no coincide con modelo_info.h (entrada %u B, salida %u B, clases %d)\n",
                  (unsigned)entrada->bytes, (unsigned)salida->bytes, N_CLASSES);
    return false;
  }
  return true;
}

// Desviacion estandar de la imagen (0..127): una pared lisa da valores bajos; una mano, altos.
static float desvio(const uint8_t* p, int n) {
  uint32_t s = 0;
  uint64_t s2 = 0;
  for (int i = 0; i < n; i++) { s += p[i]; s2 += (uint32_t)p[i] * p[i]; }
  float m = (float)s / n, v = (float)s2 / n - m * m;
  return v > 0 ? sqrtf(v) : 0.0f;
}

static void cuantizar(const uint8_t* px) {
  int8_t* d = entrada->data.int8;
  for (int i = 0; i < LADO * LADO; i++) d[i] = INPUT_LUT[px[i]];
}

static int top1(float* conf) {
  const int8_t* o = salida->data.int8;
  int t = 0;
  for (int i = 1; i < N_CLASSES; i++) if (o[i] > o[t]) t = i;
  if (conf) *conf = (o[t] - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;
  return t;
}

// Corre la imagen de referencia y la compara con lo que calculo el PC (TFLite Micro)
static void autotest() {
#if TIENE_AUTOTEST
  if (!hayModelo) return;
  cuantizar(TEST_PIXELS);
  if (interprete->Invoke() != kTfLiteOk) { autotestDif = 999; autotestOk = false; return; }
  int dif = 0;
  for (int i = 0; i < N_CLASSES; i++) {
    int d = abs((int)salida->data.int8[i] - (int)TEST_EXPECTED[i]);
    if (d > dif) dif = d;
  }
  autotestDif = dif;
#ifndef AUTOTEST_EXACTO
#define AUTOTEST_EXACTO 0
#endif
  // Si la salida esperada se calculo con el mismo TFLM de la placa, debe coincidir casi exacto.
  // Si se calculo con otro TFLM (p. ej. el de pip), los kernels redondean distinto: basta la clase.
  autotestOk = (top1(nullptr) == TEST_TOP) && (!AUTOTEST_EXACTO || dif <= 2);
  Sal.printf("Autotest del modelo: %s (clase %s, esperada %s, diferencia maxima %d%s)\n", autotestOk ? "PASA" : "FALLA",
                CLASS_LABELS[top1(nullptr)], CLASS_LABELS[TEST_TOP], dif, AUTOTEST_EXACTO ? "" : "; referencia aproximada");
#endif
}

// ============================================================================
//  Sensores
// ============================================================================
static void iniciarSensores() {
  Wire.setPins(PIN_SDA, PIN_SCL);       // U8g2 tambien llama a Wire.begin(): usara estos pines
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(I2C_HZ);
  hayOled = existeI2C(0x3C) || existeI2C(0x3D);
  hayIna = existeI2C(0x40);
  hayBh = existeI2C(0x23);
  if (!hayBh && existeI2C(0x5C)) { hayBh = true; bhDir = 0x5C; }
  if (hayBh) {                          // encendido + medicion continua en alta resolucion
    Wire.beginTransmission(bhDir); Wire.write(0x01); Wire.endTransmission();
    Wire.beginTransmission(bhDir); Wire.write(0x10); Wire.endTransmission();
  }
  if (hayIna) hayIna = ina.begin(&Wire);
  if (hayOled) {
    oled.setBusClock(I2C_HZ);
    oled.begin();
  }
}

static void leerLuz() {
  if (!hayBh) return;
  if (Wire.requestFrom((int)bhDir, 2) == 2) {
    uint16_t raw = ((uint16_t)Wire.read() << 8) | Wire.read();
    lux = raw / 1.2f;                   // formula de la hoja de datos
  }
  if (lux < 0) return;
  const float h = LUX_HISTERESIS;
  if (estadoLuz == 1) {
    if (lux < LUX_POCA) estadoLuz = 0;
    else if (lux > LUX_MUCHA) estadoLuz = 2;
  } else if (estadoLuz == 0) {
    if (lux > LUX_POCA * (1 + h)) estadoLuz = (lux > LUX_MUCHA) ? 2 : 1;
  } else {
    if (lux < LUX_MUCHA * (1 - h)) estadoLuz = (lux < LUX_POCA) ? 0 : 1;
  }
}

static void leerIna() {
  if (!hayIna) return;
  inaV = ina.getBusVoltage_V();
  inaMA = ina.getCurrent_mA();
  inaMW = ina.getPower_mW();
}

// ============================================================================
//  Mensajes al PC (lineas que empiezan con '@' + JSON; el resto es texto para humanos)
// ============================================================================
static void enviarEstado() {
  Sal.printf("@{\"ev\":\"estado\",\"palabra\":\"%s\",\"pausa\":%d,\"lux\":%.1f,\"luz\":\"%s\",\"V\":%.2f,\"mA\":%.1f,\"mW\":%.0f,"
                "\"ina\":%d,\"ms\":%.0f,\"fps\":%.2f,\"total\":%d}\n",
                dictado.palabra(), pausa ? 1 : 0, lux, hayBh ? LUZ_COD[estadoLuz] : "na", inaV, inaMA, inaMW, hayIna ? 1 : 0,
                msInferencia, msCuadro > 0 ? 1000.0f / msCuadro : 0.0f, dictado.total());
}

static void enviarInfo() {
  Sal.tomar();
  Sal.printf("@{\"ev\":\"info\",\"modelo\":\"%s\",\"n\":%d,\"clases\":\"", MODELO_NOMBRE, N_CLASSES);
  for (int i = 0; i < N_CLASSES; i++) Sal.printf("%s%s", i ? "," : "", CLASS_LABELS[i]);
  Sal.printf("\",\"arena_kb\":%d,\"arena_usada\":%u,\"arena_psram\":%d,\"autotest\":%d,\"autotest_dif\":%d,"
                "\"cam\":%d,\"cam_rgb\":%d,\"oled\":%d,\"bh\":%d,\"ina\":%d,\"psram\":%d,\"ventana\":%d,\"votos\":%d,"
                "\"rot\":%d,\"espejo\":%d,\"video\":%d,\"pc\":1}\n",
                ARENA_KB, hayModelo ? (unsigned)interprete->arena_used_bytes() : 0u, arenaEnPsram ? 1 : 0,
                autotestOk ? 1 : 0, autotestDif, hayCam ? 1 : 0, camRgb ? 1 : 0, hayOled ? 1 : 0, hayBh ? 1 : 0,
                hayIna ? 1 : 0, psramFound() ? 1 : 0, VENTANA, VOTOS_MIN, rotacion * 90, espejo ? 1 : 0, VIDEO_LADO);
  Sal.soltar();
}

static void enviarImagen() {
  static const char HEX_D[] = "0123456789abcdef";
  if (!hayImagen) { Sal.println("@{\"ev\":\"error\",\"msg\":\"aun no hay imagen\"}"); return; }
  Sal.tomar();
  Sal.printf("@{\"ev\":\"img\",\"w\":%d,\"h\":%d,\"n\":%u,\"lux\":%.1f,\"hex\":\"", LADO, LADO, (unsigned)cuadros, lux);
  char buf[257];
  int k = 0;
  for (int i = 0; i < LADO * LADO; i++) {
    buf[k++] = HEX_D[img96[i] >> 4];
    buf[k++] = HEX_D[img96[i] & 15];
    if (k == 256) { buf[k] = 0; Sal.print(buf); k = 0; }
  }
  buf[k] = 0;
  Sal.print(buf);
  Sal.println("\"}");
  Sal.soltar();
}

// ============================================================================
//  Orientacion y video HD
// ============================================================================
// Copia un cuadrado n x n girandolo (rot x 90 grados en sentido horario) y, si se pide, en espejo.
static void orientar(const uint8_t* src, uint8_t* dst, int n, int rot, bool esp) {
  for (int r = 0; r < n; r++) {
    uint8_t* d = dst + r * n;
    for (int c0 = 0; c0 < n; c0++) {
      int c = esp ? n - 1 - c0 : c0;
      int rs, cs;
      switch (rot) {
        case 1: rs = n - 1 - c; cs = r; break;            // 90 horario
        case 2: rs = n - 1 - r; cs = n - 1 - c; break;    // 180
        case 3: rs = c; cs = n - 1 - r; break;            // 270 horario (90 antihorario)
        default: rs = r; cs = c; break;
      }
      d[c0] = src[rs * n + cs];
    }
  }
}

static void guardarOrientacion() {
  prefs.putUChar("rot", (uint8_t)rotacion);
  prefs.putBool("esp", espejo);
  voto.reiniciar();
  enviarInfo();
}

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static void enviarBase64(const uint8_t* p, size_t n) {
  char buf[512];
  size_t k = 0;
  for (size_t i = 0; i < n; i += 3) {
    uint32_t v = (uint32_t)p[i] << 16;
    if (i + 1 < n) v |= (uint32_t)p[i + 1] << 8;
    if (i + 2 < n) v |= p[i + 2];
    buf[k++] = B64[(v >> 18) & 63];
    buf[k++] = B64[(v >> 12) & 63];
    buf[k++] = i + 1 < n ? B64[(v >> 6) & 63] : '=';
    buf[k++] = i + 2 < n ? B64[v & 63] : '=';
    if (k >= sizeof(buf) - 4) { Serial.write((const uint8_t*)buf, k); k = 0; }
  }
  if (k) Serial.write((const uint8_t*)buf, k);
}

// Tarea del nucleo 0: mientras la app lo pida, manda el cuadrado central de la camara en JPEG.
// Va aparte del reconocimiento (nucleo 1), asi el video es fluido aunque la red tarde ~350 ms.
static void tareaVideo(void*) {
  const int L = VIDEO_LADO;
  uint8_t* crudo = (uint8_t*)heap_caps_malloc((size_t)L * L, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  uint8_t* listo = (uint8_t*)heap_caps_malloc((size_t)L * L, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!crudo || !listo) { Sal.println("ERROR: sin memoria para el video"); vTaskDelete(nullptr); return; }
  for (;;) {
    if (!vivoHD || !hayCam) { vTaskDelay(pdMS_TO_TICKS(60)); continue; }
    if (millis() - tVivoHD > 6000) { vivoHD = false; continue; }   // la app dejo de pedirlo
    uint32_t t0 = millis();
    xSemaphoreTake(mtxCam, portMAX_DELAY);
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) {
      int w = fb->width, h = fb->height, lado = w < h ? w : h;
      int x0 = (w - lado) / 2, y0 = (h - lado) / 2;
      for (int r = 0; r < L; r++) {                 // recorte central (y reduccion simple si L < lado)
        int ys = y0 + r * lado / L;
        for (int c = 0; c < L; c++) {
          int i = ys * w + x0 + c * lado / L;
          if (camRgb) {
            uint16_t q = ((uint16_t)fb->buf[2 * i] << 8) | fb->buf[2 * i + 1];
            uint32_t R = ((q >> 11) & 0x1F) * 255 / 31, G = ((q >> 5) & 0x3F) * 255 / 63, B = (q & 0x1F) * 255 / 31;
            crudo[r * L + c] = (uint8_t)((R * 19595 + G * 38470 + B * 7471 + 0x8000) >> 16);
          } else {
            crudo[r * L + c] = fb->buf[i];
          }
        }
      }
      esp_camera_fb_return(fb);
    }
    xSemaphoreGive(mtxCam);
    if (!fb) { vTaskDelay(pdMS_TO_TICKS(20)); continue; }
    orientar(crudo, listo, L, rotacion, espejo);
    uint8_t* jpg = nullptr;
    size_t len = 0;
    if (fmt2jpg(listo, (size_t)L * L, L, L, PIXFORMAT_GRAYSCALE, VIDEO_CALIDAD, &jpg, &len) && jpg) {
      nVideo++;
      Sal.tomar();
      Sal.printf("@{\"ev\":\"jpg\",\"n\":%u,\"w\":%d,\"h\":%d,\"ms\":%u,\"b64\":\"", (unsigned)nVideo, L, L, (unsigned)msVideo);
      enviarBase64(jpg, len);
      Serial.write((const uint8_t*)"\"}\n", 3);
      Sal.soltar();
      free(jpg);
    }
    msVideo = millis() - t0;
    int32_t espera = (int32_t)(1000 / VIDEO_FPS_MAX) - (int32_t)msVideo;
    vTaskDelay(pdMS_TO_TICKS(espera > 5 ? espera : 5));
  }
}

// ============================================================================
//  Acciones del dictado
// ============================================================================
static void registrarPalabra() {
  if (mandaPC()) {                               // la palabra la lleva el PC: solo se le avisa (boton BOOT)
    Sal.println("@{\"ev\":\"palabra\",\"p\":\"\",\"total\":0}");
    avisar("Registrada!", 1200);
    return;
  }
  if (dictado.registrar()) {
    Sal.printf("@{\"ev\":\"palabra\",\"p\":\"%s\",\"total\":%d}\n", dictado.reciente(0), dictado.total());
    Sal.printf("Palabra registrada: %s\n", dictado.reciente(0));
    avisar("Registrada!", 1200);
  } else {
    avisar("Palabra vacia", 1200);
  }
}
static void borrarLetra() {
  if (mandaPC()) { Sal.println("@{\"ev\":\"borrar\",\"palabra\":\"\"}"); return; }
  if (dictado.borrarLetra()) Sal.printf("@{\"ev\":\"borrar\",\"palabra\":\"%s\"}\n", dictado.palabra());
}
static void borrarPalabra() {
  dictado.borrarPalabra();
  voto.reiniciar();
  Sal.println("@{\"ev\":\"borrar\",\"palabra\":\"\"}");
}

// ============================================================================
//  Entrada: puerto serie y boton
// ============================================================================
static bool lineaConComando = false, ultimoCR = false;
static void atenderSerie() {
  while (Serial.available()) {
    int ch = Serial.read();
    if (nLineaPC >= 0) {                                          // leyendo "#...": no son comandos
      if (ch == '\r' || ch == '\n') {
        lineaPC[nLineaPC] = 0;
        procesarPC(lineaPC);
        nLineaPC = -1;
        lineaConComando = false;
        ultimoCR = (ch == '\r');
      } else if (nLineaPC < (int)sizeof(lineaPC) - 1) {
        lineaPC[nLineaPC++] = (char)ch;
      }
      continue;
    }
    if (ch == '\n' && ultimoCR) { ultimoCR = false; continue; }   // "\r\n" cuenta como un solo Enter
    ultimoCR = (ch == '\r');
    if (ch == '\r' || ch == '\n') {
      if (!lineaConComando) registrarPalabra();                  // linea vacia = Enter
      lineaConComando = false;
      continue;
    }
    lineaConComando = true;
    switch (ch) {
      case '#': nLineaPC = 0; break;                                // lo que reconoce el PC
      case '<': case 8: borrarLetra(); break;
      case 'x': case 'X': borrarPalabra(); break;
      case 'p': case 'P':
        pausa = !pausa;
        voto.reiniciar();
        Sal.printf("@{\"ev\":\"pausa\",\"on\":%d}\n", pausa ? 1 : 0);
        break;
      case 'v': case 'V': enviarImagen(); break;
      case 'o': case 'O': vivo = true; tVivo = millis(); break;     // video en vivo: se renueva con cada 'o'
      case 'f': case 'F': vivo = false; vivoHD = false; break;
      case 'h': case 'H': tVivoHD = millis(); vivoHD = true; break;   // video HD: se renueva con cada 'h'
      case 'r': case 'R': rotacion = (rotacion + 1) & 3; guardarOrientacion(); break;
      case 'm': case 'M': espejo = !espejo; guardarOrientacion(); break;
      case 'z': case 'Z': rotacion = (CAM_ROTACION / 90) & 3; espejo = CAM_ESPEJO_SW; guardarOrientacion(); break;
      case 'i': case 'I': enviarInfo(); break;
      case 's': case 'S': enviarEstado(); break;
      case 't': case 'T': autotest(); enviarInfo(); break;
      default: break;                                               // espacios u otros: se ignoran
    }
  }
}

static void atenderBoton() {
#if USAR_BOTON_BOOT
  int e = eventoBoton;
  if (!e) return;
  eventoBoton = 0;
  if (e == 1) registrarPalabra();
  else { borrarLetra(); avisar("Letra borrada", 1200); }
#endif
}

// ============================================================================
//  Un cuadro: capturar -> preprocesar -> red -> votacion
// ============================================================================
static void devolverCuadro(camera_fb_t* fb) {
  xSemaphoreTake(mtxCam, portMAX_DELAY);
  esp_camera_fb_return(fb);
  xSemaphoreGive(mtxCam);
}

static void reconocerCuadro() {
  uint32_t t0 = millis();
  xSemaphoreTake(mtxCam, portMAX_DELAY);
  camera_fb_t* fb = esp_camera_fb_get();
  xSemaphoreGive(mtxCam);
  if (!fb) { erroresCam++; return; }
  int w = fb->width, h = fb->height, lado = w < h ? w : h;
  const uint8_t* gris = fb->buf;
  if (camRgb) {
    if (!bufGris) bufGris = (uint8_t*)heap_caps_malloc((size_t)w * h, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!bufGris) bufGris = (uint8_t*)malloc((size_t)w * h);
    if (!bufGris) { devolverCuadro(fb); return; }
    rgb565AGris(fb->buf, w * h, bufGris);
    gris = bufGris;
  }
  if (coefs.entrada != lado) {                      // primera vez (o si cambia el tamano)
    pre::calcular(coefs, lado, LADO, PREPROC_BILINEAL);
    free(bufTmp);
    bufTmp = (uint8_t*)malloc((size_t)lado * LADO);
  }
  if (!bufTmp || !coefs.k) { devolverCuadro(fb); return; }
  pre::recortarYReducir(gris, w, h, coefs, bufTmp, img96);
  devolverCuadro(fb);
  if (rotacion || espejo) {                         // girar el 96x96 da lo mismo que girar el cuadro (es cuadrado)
    orientar(img96, img96tmp, LADO, rotacion, espejo);
    memcpy(img96, img96tmp, sizeof img96);
  }
  hayImagen = true;

  ultimoDesvio = desvio(img96, LADO * LADO);
  float conf = 0;
  int top = -1;
  if (ultimoDesvio >= DESVIO_MIN_MANO) {           // hay algo en la imagen: se corre la red
    cuantizar(img96);
    uint32_t t1 = micros();
    if (interprete->Invoke() != kTfLiteOk) { Sal.println("ERROR: Invoke"); return; }
    msInferencia = (micros() - t1) / 1000.0f;
    top = top1(&conf);
  }
  bool valida = top >= 0 && !esNada(top) && conf >= UMBRAL_CUADRO;
  ultimaTop = top; ultimaConf = conf; ultimaValida = valida;
  int aceptada = voto.actualizar(valida ? top : -1, valida ? conf : 1.0f);
  cuadros++;
  msCuadro = millis() - t0;

#if ENVIAR_CADA_CUADRO
  Sal.printf("@{\"ev\":\"pred\",\"l\":\"%s\",\"c\":%.2f,\"ok\":%d,\"ms\":%.0f,\"d\":%.1f}\n", top >= 0 ? CLASS_LABELS[top] : "",
                conf, valida ? 1 : 0, top >= 0 ? msInferencia : 0.0f, ultimoDesvio);
#endif
  if (vivo) enviarImagen();                        // un cuadro de 96x96 por inferencia (~2.7 por segundo)
  if (aceptada >= 0) {
    if (dictado.agregar(CLASS_LABELS[aceptada])) {
      Sal.printf("@{\"ev\":\"letra\",\"l\":\"%s\",\"c\":%.2f,\"palabra\":\"%s\"}\n", CLASS_LABELS[aceptada],
                    voto.confMedia(aceptada), dictado.palabra());
    } else {
      avisar("Palabra llena", 1200);
    }
  }
}

// ============================================================================
//  Pantalla
// ============================================================================
static void dibujar() {
  if (!hayOled) return;
  char s[40];
  oled.clearBuffer();

  // Barra superior: luz (invertida si hay poca o mucha luz) + corriente si hay INA219
  oled.setFont(u8g2_font_6x10_tf);
  if (!hayBh) snprintf(s, sizeof s, "Luz: sin sensor");
  else snprintf(s, sizeof s, "%s %.0f lx", LUZ_TXT[estadoLuz], lux);
  if (hayBh && estadoLuz != 1) {
    oled.drawBox(0, 0, 128, 11);
    oled.setDrawColor(0);
    oled.drawStr(2, 9, s);
    oled.setDrawColor(1);
  } else {
    oled.drawStr(0, 9, s);
    if (hayIna) {
      char e[12];
      snprintf(e, sizeof e, "%.0fmA", inaMA);
      oled.drawStr(128 - oled.getStrWidth(e), 9, e);
    }
  }

  // Letra grande del ultimo cuadro + barra de confianza
  oled.setFont(u8g2_font_logisoso32_tr);
  const bool pc = mandaPC();
  const bool pcValida = pc && pcLetra[0] && strcmp(pcLetra, "NADA") != 0 && pcConf >= 45;
  const char* L = !hayCam ? "?" : pausa ? "||" : pc ? (pcValida ? pcLetra : "-") : (ultimaValida ? CLASS_LABELS[ultimaTop] : "-");
  oled.drawStr(2, 48, L);
  int barra = pc ? pcConf * 34 / 100 : (int)(ultimaConf * 34);
  if (barra < 0) barra = 0;
  if (barra > 34) barra = 34;
  oled.drawFrame(0, 52, 36, 5);
  if (pc ? pcValida : ultimaValida) oled.drawBox(1, 53, barra, 3);

  // Palabra en construccion (las ultimas 9 letras) con cursor
  oled.setFont(u8g2_font_6x10_tf);
  oled.drawStr(40, 21, "Palabra:");
  oled.setFont(u8g2_font_9x15B_tf);
  const char* p = pc ? pcPalabra : dictado.palabra();
  size_t n = strlen(p);
  snprintf(s, sizeof s, "%s_", n > 8 ? p + (n - 8) : p);
  oled.drawStr(40, 37, s);

  // Linea de estado: aviso temporal, pausa o progreso de la votacion
  oled.setFont(u8g2_font_6x10_tf);
  if (millis() < avisoHasta) {
    oled.drawStr(40, 49, aviso);
  } else if (!hayCam || !hayModelo) {
    oled.drawStr(40, 49, !hayCam ? "Sin camara" : "Sin modelo");
  } else if (pausa) {
    oled.drawStr(40, 49, "En pausa");
  } else if (pc) {
    if (pcValida && pcVotos > 0) snprintf(s, sizeof s, "PC %s %d/%d", pcLetra, pcVotos, pcVotosMin);
    else snprintf(s, sizeof s, "PC: Enter=registra");
    oled.drawStr(40, 49, s);
  } else {
    int c, v = voto.votosLider(&c);
    if (c < N_CLASSES && v > 0) snprintf(s, sizeof s, "%s %d/%d", CLASS_LABELS[c], v, VOTOS_MIN);
    else snprintf(s, sizeof s, "Enter=registrar");
    oled.drawStr(40, 49, s);
  }

  // Ultima linea: final del dictado (las palabras mas recientes que quepan)
  if (pc) {
    oled.drawStr(0, 63, ">");
    oled.drawStr(8, 63, pcDictado);
    oled.sendBuffer();
    return;
  }
  int desde = 0, largo = 0;
  for (int i = 0; i < dictado.nRecientes(); i++) {
    int l = (int)strlen(dictado.reciente(i)) + (i ? 1 : 0);
    if (largo + l > 20) break;
    largo += l;
    desde = i;
  }
  s[0] = 0;
  for (int i = desde; i >= 0 && dictado.nRecientes() > 0; i--) {
    strncat(s, dictado.reciente(i), sizeof(s) - strlen(s) - 1);
    if (i) strncat(s, " ", sizeof(s) - strlen(s) - 1);
  }
  oled.drawStr(0, 63, ">");
  oled.drawStr(8, 63, s);
  oled.sendBuffer();
}

static void pantallaInicio(const char* linea2) {
  if (!hayOled) return;
  oled.clearBuffer();
  oled.setFont(u8g2_font_9x15B_tf);
  oled.drawStr(16, 22, "SignBridge");
  oled.setFont(u8g2_font_6x10_tf);
  oled.drawStr(0, 42, linea2);
  oled.sendBuffer();
}

// ============================================================================
void setup() {
  Sal.iniciar();
  mtxCam = xSemaphoreCreateMutex();
  Serial.setTxBufferSize(16384);                   // el video HD manda ~10 KB por cuadro
  Serial.begin(115200);
  delay(1500);
  Sal.println("\n=== SignBridge embebido ===");

  iniciarSensores();
  pantallaInicio("Iniciando camara...");
  Sal.printf("OLED %s | BH1750 %s | INA219 %s\n", hayOled ? "OK" : "NO", hayBh ? "OK" : "NO", hayIna ? "OK" : "NO");

  hayCam = !CAM_FORZAR_RGB565 && iniciarCamara(PIXFORMAT_GRAYSCALE);
  if (!hayCam) {                                   // plan B: color y conversion a gris aqui
    if (!CAM_FORZAR_RGB565) esp_camera_deinit();
    hayCam = camRgb = iniciarCamara(PIXFORMAT_RGB565);
  }
  Sal.printf("Camara: %s%s | PSRAM: %s\n", hayCam ? "OK" : "ERROR (revisa la cinta y PSRAM = OPI PSRAM)",
                camRgb ? " (RGB565)" : "", psramFound() ? "si" : "NO");

  pantallaInicio("Cargando modelo...");
  hayModelo = iniciarModelo();
  if (hayModelo) {
    Sal.printf("Modelo %s: %d clases, arena usada %u B de %d KB (%s)\n", MODELO_NOMBRE, N_CLASSES,
                  (unsigned)interprete->arena_used_bytes(), ARENA_KB, arenaEnPsram ? "PSRAM" : "SRAM");
    autotest();
  }
  voto.configurar(N_CLASSES, VENTANA, VOTOS_MIN, CONF_MEDIA_MIN);

  prefs.begin("signbridge", false);                // orientacion guardada (la que elegiste desde la app)
  rotacion = prefs.getUChar("rot", (CAM_ROTACION / 90) & 3) & 3;
  espejo = prefs.getBool("esp", CAM_ESPEJO_SW);
  Sal.printf("Orientacion de la camara: giro %d grados, espejo %s\n", rotacion * 90, espejo ? "si" : "no");
  if (hayCam) xTaskCreatePinnedToCore(tareaVideo, "video", 12288, nullptr, 1, nullptr, 0);

#if USAR_BOTON_BOOT
  pinMode(PIN_BOOT, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_BOOT), isrBoton, CHANGE);
#endif
  leerLuz();
  leerIna();
  enviarInfo();
  Sal.println("Listo. Enter = registrar palabra | < = borrar letra | x = borrar palabra | p = pausa | v = imagen | r = girar | m = espejo");
}

void loop() {
  static uint32_t tLuz = 0, tIna = 0, tEstado = 0;
  atenderSerie();
  atenderBoton();
  uint32_t ahora = millis();
  if (vivo && ahora - tVivo > 6000) vivo = false;  // la app dejo de pedirlo (cerrada o sin pagina abierta)
  if (ahora - tLuz >= 300) { leerLuz(); tLuz = ahora; }
  if (ahora - tIna >= 1000) { leerIna(); tIna = ahora; }

  if (hayCam && hayModelo && !pausa && !mandaPC()) reconocerCuadro();   // con el PC al mando, la placa no gasta su red
  else delay(30);

  atenderSerie();                                  // lo que llego mientras la red calculaba
  atenderBoton();
  dibujar();
  if (millis() - tEstado >= ESTADO_CADA_MS) { enviarEstado(); tEstado = millis(); }
}
