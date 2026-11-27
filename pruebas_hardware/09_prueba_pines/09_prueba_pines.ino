// SignBridge - 09_prueba_pines
// Sirve para comprobar las soldaduras del XIAO SIN multimetro.
// Cada pin se pone en ALTO y se mira si algun otro pin "lo siente".
//  - SIN cables ni modulos en el XIAO: no debe salir ningun par. Si sale uno, esos dos pines estan en corto.
//  - Con UN cable puente entre dos pines (por ejemplo D4 y D5): debe salir justo ese par.
//    Si sale, las soldaduras de esos dos pines estan bien. Si no sale, una de las dos esta abierta.
// Ademas escanea el bus I2C en los dos sentidos (SDA=D4/SCL=D5 y al reves).
// No usa librerias externas.

#include <Wire.h>

const int PINES[] = {D0, D1, D2, D3, D4, D5, D6, D7, D8, D9, D10};
const char* NOMBRES[] = {"D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10"};
const int N = sizeof(PINES) / sizeof(PINES[0]);

void escanear(int sda, int scl, const char* tit) {
  Wire.end();
  Wire.begin(sda, scl);
  Serial.printf("I2C %s: ", tit);
  int n = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Serial.printf("0x%02X ", a); n++; }
  }
  if (n == 0) Serial.print("nada");
  Serial.println();
  Wire.end();
}

void setup() {
  Serial.begin(115200);
  delay(1500);
}

void loop() {
  Serial.println("\n=== Prueba de pines (quita todos los modulos primero) ===");
  int hallados = 0;
  for (int i = 0; i < N; i++) {
    for (int k = 0; k < N; k++) pinMode(PINES[k], INPUT_PULLDOWN);
    pinMode(PINES[i], OUTPUT);
    digitalWrite(PINES[i], HIGH);
    delay(5);
    for (int j = 0; j < N; j++) {
      if (j == i) continue;
      if (digitalRead(PINES[j]) == HIGH && j > i) {
        Serial.printf("  %s y %s estan CONECTADOS entre si\n", NOMBRES[i], NOMBRES[j]);
        hallados++;
      }
    }
  }
  for (int k = 0; k < N; k++) pinMode(PINES[k], INPUT);
  if (hallados == 0) Serial.println("  Ningun par conectado (bien si no hay cables puente).");

  escanear(D4, D5, "SDA=D4 SCL=D5");
  escanear(D5, D4, "SDA=D5 SCL=D4 (al reves)");
  escanear(D3, D6, "SDA=D3 SCL=D6");
  escanear(D6, D3, "SDA=D6 SCL=D3 (al reves)");
  delay(3000);
}
