// SignBridge - 08_prueba_hardware
// Comprueba en un solo sketch: bus I2C con BH1750 (0x23), OLED (0x3C) e INA219 (0x40).
// Librerias (Administrador de bibliotecas): "U8g2" (olikraus) y "Adafruit INA219". El BH1750 se lee a pelo, sin libreria.
// Conexiones: SDA=D3, SCL=D6 (D4/D5 tenian soldaduras abiertas), todo a 3V3 y GND (ADDR del BH1750 sin conectar).

#include <Wire.h>
#include <U8g2lib.h>
#include <Adafruit_INA219.h>

#define OLED_SH1106 1          // 1 = SH1106 (lo normal en las de 1.3"). Si se ve corrida o con ruido a un lado, prueba 0 (SSD1306).
const int PIN_SDA = D3;        // GPIO4
const int PIN_SCL = D6;        // GPIO43 (el monitor serie va por USB, asi que este pin esta libre)
uint8_t BH_ADDR = 0x23;        // ADDR sin conectar o a GND = 0x23 (a 3V3 seria 0x5C; el sketch prueba ambas)

#if OLED_SH1106
U8G2_SH1106_128X64_NONAME_F_HW_I2C oled(U8G2_R2, U8X8_PIN_NONE);   // R2 = girada 180 grados
#else
U8G2_SSD1306_128X64_NONAME_F_HW_I2C oled(U8G2_R2, U8X8_PIN_NONE);
#endif
Adafruit_INA219 ina;
bool hayOled = false, hayIna = false, hayBh = false;

bool existe(uint8_t dir) {
  Wire.beginTransmission(dir);
  return Wire.endTransmission() == 0;
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Wire.setPins(PIN_SDA, PIN_SCL);                // tambien lo usara U8g2 al llamar a Wire.begin()
  Wire.begin(PIN_SDA, PIN_SCL);

  Serial.println("--- Escaner I2C ---");
  int n = 0;
  for (uint8_t a = 1; a < 127; a++) {
    if (existe(a)) { Serial.printf("Dispositivo en 0x%02X\n", a); n++; }
  }
  if (n == 0) Serial.println("No se encontro NINGUN dispositivo: revisa SDA/SCL y alimentacion");
  hayOled = existe(0x3C);
  hayIna  = existe(0x40);
  hayBh   = existe(0x23);
  if (!hayBh && existe(0x5C)) { hayBh = true; BH_ADDR = 0x5C; }
  Serial.printf("BH1750 (0x%02X): %s | OLED (0x3C): %s | INA219 (0x40): %s\n", BH_ADDR, hayBh ? "OK" : "NO", hayOled ? "OK" : "NO", hayIna ? "OK" : "NO");
  if (hayBh) {                                   // encender y medir de forma continua (alta resolucion)
    Wire.beginTransmission(BH_ADDR); Wire.write(0x01); Wire.endTransmission();
    Wire.beginTransmission(BH_ADDR); Wire.write(0x10); Wire.endTransmission();
    delay(200);
  }
  if (hayOled) oled.begin();
  if (hayIna)  ina.begin();
}

void loop() {
  float lux = -1;
  if (hayBh && Wire.requestFrom((int)BH_ADDR, 2) == 2) {
    uint16_t raw = (Wire.read() << 8) | Wire.read();
    lux = raw / 1.2f;                            // formula del datasheet
  }

  float v = 0, i_mA = 0;
  if (hayIna) { v = ina.getBusVoltage_V(); i_mA = ina.getCurrent_mA(); }
  Serial.printf("Luz=%.1f lux | INA219: %.2f V, %.1f mA\n", lux, v, i_mA);

  if (hayOled) {
    char l[32];
    oled.clearBuffer();
    oled.setFont(u8g2_font_6x12_tf);
    oled.drawStr(0, 12, "SignBridge HW test");
    snprintf(l, sizeof l, "Luz: %.0f lx", lux);  oled.drawStr(0, 30, l);
    snprintf(l, sizeof l, "V: %.2f V", v);       oled.drawStr(0, 44, l);
    snprintf(l, sizeof l, "I: %.1f mA", i_mA);   oled.drawStr(0, 58, l);
    oled.sendBuffer();
  }
  delay(500);
}
