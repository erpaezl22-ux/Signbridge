// SignBridge - 10_prueba_alimentacion
// Comprueba, sin multimetro, si las soldaduras de 3V3 y GND del XIAO conducen.
// Usa D3 (que ya sabemos que esta bien) como sensor:
//   toca con un cable la junta de estano de 3V3 y la de D3  -> debe decir "3V3"
//   toca con un cable la junta de estano de GND y la de D3  -> debe decir "GND"
//   sin tocar nada                                          -> "flotante"
// Sin modulos ni cables en el XIAO. No usa librerias.

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("Toca D3 con 3V3, luego con GND, y mira que dice.");
}

void loop() {
  pinMode(D3, INPUT_PULLDOWN); delay(20);
  int a = digitalRead(D3);
  pinMode(D3, INPUT_PULLUP);   delay(20);
  int b = digitalRead(D3);
  const char* est = (a == 1 && b == 1) ? "3V3  (la soldadura de 3V3 conduce)"
                   : (a == 0 && b == 0) ? "GND  (la soldadura de GND conduce)"
                   : "flotante (no toca nada)";
  Serial.printf("D3: %s\n", est);
  delay(300);
}
