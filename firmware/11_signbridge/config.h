// ============================================================================
//  SignBridge - AJUSTES (lo unico que normalmente se toca)
// ============================================================================
#pragma once

// ---------- Bus I2C de los sensores (OLED, BH1750, INA219) ----------
// En tu montaje SDA y SCL quedaron cruzados respecto al plan original, por eso
// SDA va en D6 y SCL en D3. Si algun dia recableas "derecho", invierte estas dos lineas.
#define PIN_SDA            D3      // GPIO4  (igual que 08_prueba_hardware, que funciono)
#define PIN_SCL            D6      // GPIO43
#define I2C_HZ             400000  // 400 kHz: la OLED se actualiza en ~25 ms

// ---------- Pantalla OLED ----------
#define OLED_SH1106        1       // 1 = SH1106 (las de 1.3"); 0 = SSD1306 (las de 0.96")
#define OLED_GIRO          U8G2_R2 // U8G2_R0 normal, U8G2_R2 = girada 180 grados

// ---------- Camara (OV3660 de la XIAO ESP32S3 Sense) ----------
#define CAM_VOLTEO_V       1       // 1 = voltear vertical (el OV3660 suele salir al reves)
#define CAM_ESPEJO_H       0       // 1 = espejo horizontal (si las letras salen "al reves" izq/der)
#define CAM_FORZAR_RGB565  0       // 1 = pedir color y pasarlo a gris en la placa (si en escala de grises
                                   //     la imagen de la tecla C sale rara o con rayas)

// Orientacion por software (la protoboard va de lado, asi que la camara queda girada).
// Lo mas comodo es ajustarla desde la app con los botones "Girar 90°" y "Espejo" mirando el video:
// lo que elijas alli queda guardado en la placa y manda sobre estos dos valores. Comando 'z' = volver a estos.
#define CAM_ROTACION       90      // 0, 90, 180 o 270 grados en sentido horario
#define CAM_ESPEJO_SW      0       // 1 = espejo izquierda/derecha despues de girar

// Calidad de imagen del sensor (0 = como viene de fabrica; rango -2..2). Ojo: cambian lo que ve la red.
#define CAM_BRILLO         0
#define CAM_CONTRASTE      0
#define CAM_NITIDEZ        0
#define CAM_NIVEL_AE       0       // nivel de exposicion automatica (+ = mas clara)
#define CAM_AEC_NOCHE      0       // 1 = exposicion "nocturna": ayuda con poca luz, pero el video va mas lento

// ---------- Video en vivo para la app (va en el otro nucleo: no frena el reconocimiento) ----------
#define VIDEO_LADO         240     // pixeles del cuadrado que se ve en la app (240 = sin reducir, el maximo con QVGA)
#define VIDEO_CALIDAD      80      // calidad JPEG 1..100 (mas = mas nitido, pero mas datos por USB)
#define VIDEO_FPS_MAX      12      // tope de cuadros por segundo del video

// ---------- Reconocimiento ----------
#define UMBRAL_CUADRO      0.60f   // confianza minima de UN cuadro para contar como letra
#define VENTANA            8       // ultimos cuadros que votan
#define VOTOS_MIN          5       // votos minimos de la misma letra para aceptarla
#define CONF_MEDIA_MIN     0.60f   // confianza media minima de esos votos
#define MAX_LETRAS         16      // largo maximo de una palabra
#define DESVIO_MIN_MANO    12.0f   // si la imagen 96x96 es casi uniforme (desviacion < esto) = "sin mano":
                                   // no se corre la red (ahorra tiempo y energia). En el dataset publico,
                                   // las fotos con mano tienen desviacion >= 16. Pon 0 para desactivar.

// ---------- Luz (BH1750) ----------
#define LUX_POCA           100.0f  // por debajo: "POCA LUZ"
#define LUX_MUCHA          2000.0f // por encima: "MUCHA LUZ"
#define LUX_HISTERESIS     0.15f   // 15 % para que el aviso no parpadee en el limite

// ---------- Boton BOOT de la XIAO (GPIO0) ----------
// Pulsacion corta = registrar la palabra (igual que Enter)
// Pulsacion larga = borrar la ultima letra
#define USAR_BOTON_BOOT    1
#define PULSACION_LARGA_MS 700

// ---------- Memoria del modelo ----------
#define ARENA_KB           120     // memoria de trabajo de TensorFlow Lite Micro (SRAM interna); la CNN usa ~60 KB

// ---------- Mensajes al PC ----------
#define ENVIAR_CADA_CUADRO 1       // 1 = manda cada prediccion a la app (para la barra de confianza)
#define ESTADO_CADA_MS     1000    // cada cuanto manda luz/energia/palabra a la app
