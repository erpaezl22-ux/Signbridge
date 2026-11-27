"""
SignBridge - reconocimiento en el PC.

La placa sigue haciendo todo lo de hardware (camara, orientacion, luz, OLED) y manda el video HD
(240x240 en gris, JPEG, ~10 cuadros/s). Aqui cada cuadro se reduce a 96x96 igual que en la placa
(cuadrado central + Pillow BOX) y lo clasifica un MobileNetV2 (modelo/signbridge_pc.onnx) con onnxruntime.
La votacion es la misma del firmware (palabra.h): una letra se acepta UNA vez por sena.
"""
import io
import json
import os
import threading
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(AQUI, "modelo", "signbridge_pc.onnx")


class Votacion:
    """Copia de la clase Votacion de 11_signbridge/palabra.h. etiqueta -1 = sin sena clara."""

    def __init__(self, n_clases, ventana=10, votos_min=7, conf_min=0.6):
        self.n, self.k, self.votos_min, self.conf_min = n_clases, ventana, votos_min, conf_min
        self.reiniciar()

    def reiniciar(self):
        self.buf = []                      # (slot, conf)
        self.armado = True
        self.ultima = -2

    def actualizar(self, etiqueta, conf):
        slot = self.n if etiqueta < 0 or etiqueta >= self.n else etiqueta
        self.buf.append((slot, conf))
        del self.buf[:-self.k]
        may = self._mayoria()
        if may == -2:
            return -1
        if may == self.n:
            self.armado = True
            return -1
        if self.armado or may != self.ultima:
            self.armado = False
            self.ultima = may
            return may
        return -1

    def lider(self):
        """(clase, votos) de la mas votada entre las letras"""
        cuenta = {}
        for s, _ in self.buf:
            if s != self.n:
                cuenta[s] = cuenta.get(s, 0) + 1
        if not cuenta:
            return -1, 0
        c = max(cuenta, key=cuenta.get)
        return c, cuenta[c]

    def _mayoria(self):
        cuenta, suma = {}, {}
        for s, c in self.buf:
            cuenta[s] = cuenta.get(s, 0) + 1
            suma[s] = suma.get(s, 0.0) + c
        if not cuenta:
            return -2
        mejor = max(cuenta, key=cuenta.get)
        votos = cuenta[mejor]
        if votos < self.votos_min:
            return -2
        if mejor != self.n and suma[mejor] / votos < self.conf_min:
            return -2
        return mejor


def a_96(jpeg_bytes):
    """JPEG del video -> gris 96x96 (cuadrado central + BOX, como la placa y como el entrenamiento)"""
    from PIL import Image
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if im.size != (96, 96):
        im = im.resize((96, 96), Image.BOX)
    return np.asarray(im, dtype=np.uint8)


def disponible(ruta=MODELO):
    """'' si se puede usar; si no, el motivo"""
    if not os.path.exists(ruta):
        return f"no existe {ruta}"
    try:
        import onnxruntime  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as e:
        return f"falta una libreria ({e.name}): pip install onnxruntime pillow numpy"
    return ""


class ReconocedorPC:
    def __init__(self, estado, ruta=MODELO, ventana=8, votos=5, conf_media=0.55, umbral_cuadro=0.45, enviar_placa=None):
        import onnxruntime as ort
        self.estado = estado
        self.sesion = ort.InferenceSession(ruta, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name
        with open(os.path.splitext(ruta)[0] + ".json", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.clases = self.meta["clases"]
        self.nada = self.clases.index("NADA") if "NADA" in self.clases else -1
        self.umbral = umbral_cuadro
        self.voto = Votacion(len(self.clases), ventana, votos, conf_media)
        self.cfg = {"ventana": ventana, "votos": votos, "conf_media": conf_media, "umbral_cuadro": umbral_cuadro}
        self.t_cuadros = []
        self.enviar_placa = enviar_placa       # para que la OLED muestre lo mismo que la pagina
        threading.Thread(target=self._bucle, daemon=True).start()

    def clasificar(self, img96):
        t0 = time.perf_counter()
        p = self.sesion.run(None, {self.entrada: img96.astype(np.float32)[None, :, :, None]})[0][0]
        return p, (time.perf_counter() - t0) * 1000

    def reiniciar(self):
        self.voto.reiniciar()

    def _bucle(self):
        est = self.estado
        ultimo = -1
        while True:
            with est.cond_video:
                est.cond_video.wait_for(lambda: est.jpg_n != ultimo, timeout=2)
                n, datos = est.jpg_n, est.jpg
            if datos is None or n == ultimo:
                continue
            ultimo = n
            if est.pausa_pc:
                continue
            try:
                img = a_96(datos)
            except Exception:
                continue
            p, ms = self.clasificar(img)
            top = int(p.argmax())
            conf = float(p[top])
            etiqueta = -1 if top == self.nada or conf < self.umbral else top
            aceptada = self.voto.actualizar(etiqueta, conf)
            lider, votos = self.voto.lider()
            ahora = time.time()
            self.t_cuadros.append(ahora)
            del self.t_cuadros[:-20]
            fps = (len(self.t_cuadros) - 1) / (self.t_cuadros[-1] - self.t_cuadros[0]) if len(self.t_cuadros) > 2 else 0.0
            est.pred_pc(self.clases[top], conf, int(etiqueta >= 0), ms, float(img.std()), votos, fps)
            if aceptada >= 0:
                est.agregar_letra(self.clases[aceptada], conf)
            # Solo si el firmware lo entiende (info "pc":1). Un firmware viejo leeria cada letra de la linea
            # como un comando (R = girar, P = pausa, T = autotest...) y la placa se volveria loca.
            if self.enviar_placa and (est.info or {}).get("pc") == 1:
                self.enviar_placa(self.linea_placa(self.clases[top], conf, int(etiqueta >= 0), votos))

    def linea_placa(self, letra, conf, ok, votos):
        """'#L|conf|ok|palabra|votos|votosMin|dictado': la placa lo pinta en la OLED"""
        limpio = lambda t: "".join(c for c in t.upper() if c.isalnum() or c == " ")
        with self.estado.lock:
            palabra = self.estado.palabra
            cola = " ".join(self.estado.dictado[-6:])
        cola = cola[-20:].lstrip()
        return f"#{limpio(letra)}|{int(round(conf * 100))}|{ok}|{limpio(palabra)}|{votos}|{self.cfg['votos']}|{limpio(cola)}"
