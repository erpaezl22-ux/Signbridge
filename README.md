# SignBridge

Reconocimiento en tiempo real de las **21 letras estáticas** del alfabeto manual de la **Lengua de Señas Colombiana (LSC)** con una **Seeed XIAO ESP32S3 Sense** (cámara OV3660) y un modelo complementario en el PC.

Proyecto integrador · Ingeniería de Datos e Inteligencia Artificial · Universidad Santo Tomás, Tunja (2026)
Autor: **Esteban Rolando Paez Lesmes**

![Interfaz de dictado](docs/capturas/interfaz.png)

## Cómo funciona

- **Placa (ESP32-S3):** toma la imagen en gris, recorta el cuadro central, corrige la orientación, la reduce a 96×96 y la clasifica con una red INT8 de 70,5 KB (TensorFlow Lite Micro). Muestra letra, palabra y aviso de luz en una OLED SH1106. Un sensor BH1750 mide la luz.
- **PC:** recibe el video 240×240 por USB, lo clasifica con MobileNetV2 (ONNX Runtime), acepta cada letra con una ventana de votación (5 de 8 cuadros) y arma las palabras en una página web. El resultado vuelve a la OLED.
- Si el PC se desconecta, a los 3 s la placa vuelve a reconocer sola.

## Contenido

| Carpeta | Qué hay |
|---|---|
| `firmware/11_signbridge/` | Firmware final de la placa (Arduino) |
| `app/` | App del PC: servidor Flask, páginas web (dictado y captura), reconocedor ONNX, pruebas |
| `ml/` | Scripts de entrenamiento (placa y PC), exportación y métricas de cada entrenamiento (`runs/`) |
| `pruebas_hardware/` | Sketches de prueba de cámara, pines, sensores y alimentación |
| `dataset_propio/` | Dataset propio capturado con la placa (P01–P03, 21 letras + NADA) |
| `docs/` | Informe final (IEEE, inglés), informe original en español, póster, video de exposición y capturas |

## Resultados medidos

| Medida | Valor |
|---|---|
| Exactitud con una persona no vista (P03) | PC 32,8 % · placa 7,7 % (azar 4,5 %) |
| Exactitud con las mismas personas | PC 84,6 % · placa 65,3 % |
| Inferencia | placa 350 ms por cuadro · PC 5,3 ms por cuadro (11,2 cuadros/s) |
| Recursos de la placa | Flash 17 %, RAM 20 %, arena 57,5 de 120 KB |

## Cómo usarlo

1. **Firmware:** abre `firmware/11_signbridge/11_signbridge.ino` en Arduino IDE, placa *XIAO_ESP32S3*, PSRAM *OPI PSRAM*, *USB CDC On Boot: Enabled*. Librerías: *Chirale_TensorFlowLite*, *U8g2* y *Adafruit INA219* (el BH1750 se lee directo por I2C). Pines I2C: SDA = D3, SCL = D6.
2. **App del PC** (Python 3.10 o superior):
   ```
   cd app
   pip install flask pyserial onnxruntime pillow numpy
   python app_dictado.py
   ```
   Abre http://127.0.0.1:5000. Sin placa: `python app_dictado.py --demo`.
3. **Entrenamiento:** ver los comentarios al inicio de `ml/entrenar.py` (placa) y `ml/entrenar_pc.py` (PC).

## Datos

- Dataset público: *Colombian Sign Language (LSC) Alphabet* (Kaggle).
- **Dataset propio** (`dataset_propio/`): 1788 imágenes 96×96 en gris de 3 personas con códigos anónimos (P01, P02, P03), capturadas con la propia placa desde la página `/captura` de la app. `labels.csv` describe cada foto (persona, letra, mano, fecha, lux). La clase NADA incluye caras, grabadas con permiso de las personas.

## Limitaciones

Solo letras estáticas (G, H, J, Ñ, S y Z tienen movimiento y quedan como trabajo futuro). No es un traductor completo de LSC ni reemplaza a un intérprete. La exactitud baja con personas y fondos que el modelo no vio; el sensor INA219 no dio lecturas válidas.
