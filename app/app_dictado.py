"""SignBridge - app de DICTADO en el PC.

La placa hace todo el reconocimiento (camara -> red -> votacion -> palabra). Esta app:
  - lee por USB lo que manda la placa (lineas que empiezan con '@' y traen JSON),
  - muestra en el navegador la letra, la palabra en construccion, la luz y el dictado,
  - con Enter registra la palabra (le manda Enter a la placa), Retroceso borra la ultima letra,
  - guarda letras y palabras en SQLite (signbridge.db) y el texto en dictado.txt.

Uso:
  python app_dictado.py                  # busca la placa sola (USB de Espressif)
  python app_dictado.py --puerto COM5    # puerto a mano
  python app_dictado.py --demo           # sin placa: simulador, para probar la app
Luego abre http://127.0.0.1:5000  (no hace falta internet)

Teclas en la pagina: Enter = registrar palabra | Retroceso = borrar letra | Esc = borrar palabra
                     P = pausa | C = ver lo que ve la camara
"""
import argparse
import base64
import csv
import re
import json
import math
import os
import random
import sqlite3
import struct
import threading
import time
import zlib
from datetime import datetime

from flask import Flask, Response, jsonify, request

from core import Dictionary

HERE = os.path.dirname(os.path.abspath(__file__))
ESPRESSIF_VID = 0x303A
LETRAS_ESTATICAS = "ABCDEFIKLMNOPQRTUVWXY"          # 21 letras sin movimiento (sin G H J N~ S Z)
CLASES_CAPTURA = list(LETRAS_ESTATICAS) + ["NADA"]   # NADA = todo lo que no es una letra (cara, fondo, cuerpo...)
DATASET = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset_propio"))


# ---------------------------------------------------------------------------
#  Estado compartido (lo escriben los hilos de la placa y lo lee la pagina)
# ---------------------------------------------------------------------------
class Estado:
    def __init__(self, db_path, txt_path, diccionario):
        self.lock = threading.Lock()
        self.diccionario = diccionario
        self.txt_path = txt_path
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.executescript(
            """CREATE TABLE IF NOT EXISTS letters(ts REAL, letter TEXT, conf REAL, device TEXT);
               CREATE TABLE IF NOT EXISTS words(ts REAL, word TEXT, known INTEGER, n INTEGER);""")
        self.conectado = False
        self.puerto = ""
        self.info = {}
        self.pred = {"l": "", "c": 0.0, "ok": 0, "ms": 0, "d": 0.0}
        self.palabra = ""
        self.dictado = []                 # palabras registradas en esta sesion
        self.letras = []                  # ultimas letras aceptadas
        self.sensores = {}
        self.pausa = False
        self.imagen = None                # (ts, bytes, w, h) del ultimo cuadro
        self.img_n = 0                    # cuantas imagenes 96x96 han llegado
        self.img_cuadro = -1              # numero de cuadro (de la placa) de la ultima imagen 96x96
        self.jpg = None                   # ultimo cuadro del video HD (bytes JPEG)
        self.jpg_n = 0
        self.cond_video = threading.Condition()
        self.captura = {"activa": False, "persona": "", "letra": "", "hechas": 0, "n": 0, "msg": "", "error": ""}
        self.vivo_deseado = True          # el usuario quiere ver el video en vivo
        self.t_cliente = 0.0              # ultima vez que una pagina pidio el estado
        self.consola = []                 # texto que la placa manda para humanos
        self.t_ultimo = 0.0
        self.evento_img = threading.Event()
        # --- reconocimiento doble: la placa sigue con su modelo (OLED) y el PC con el grande (pagina y dictado) ---
        self.modo_pc = False
        self.pausa_pc = False
        self.pausa_placa = False
        self.reconocedor = None
        self.pc = {}                      # ms, fps, votos del reconocedor del PC
        self.placa_pred = {}              # lo que dice el modelo de la placa (modo pc)
        self.placa_palabra = ""
        self._enter_desde_app = 0.0       # hora del ultimo Enter/borrar de la app (para no aplicarlo dos veces
        self._borrar_desde_app = 0.0      # cuando la placa responde con su propio evento)

    # -- dictado cuando reconoce el PC --
    def agregar_letra(self, letra, conf, dispositivo="pc"):
        ahora = time.time()
        with self.lock:
            if len(self.palabra) >= 16:
                return
            self.palabra += letra
            self.letras.append({"l": letra, "c": round(float(conf), 2), "ts": ahora})
            del self.letras[:-12]
            self.db.execute("INSERT INTO letters VALUES (?,?,?,?)", (ahora, letra, float(conf), dispositivo))
            self.db.commit()

    def _registrar(self, p):
        p = p.upper()
        if p:
            ahora = time.time()
            self.dictado.append(p)
            self.db.execute("INSERT INTO words VALUES (?,?,?,?)", (ahora, p, int(self.diccionario.known(p)), len(p)))
            self.db.commit()
            with open(self.txt_path, "a", encoding="utf-8") as fh:
                fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{p}\n")
        self.palabra = ""

    def comando_pc(self, accion):
        """enter / borrar / limpiar / pausa cuando el que reconoce es el PC"""
        with self.lock:
            if accion == "enter":
                self._registrar(self.palabra)
            elif accion == "borrar":
                self.palabra = self.palabra[:-1]
            elif accion == "limpiar":
                self.palabra = ""
            elif accion == "pausa":
                self.pausa_pc = not self.pausa_pc
        if self.reconocedor and accion in ("enter", "limpiar", "pausa"):
            self.reconocedor.reiniciar()

    def pred_pc(self, letra, conf, ok, ms, desvio, votos, fps):
        with self.lock:
            self.t_ultimo = time.time()
            self.pred = {"l": letra, "c": round(conf, 3), "ok": ok, "ms": round(ms, 1), "d": round(desvio, 1)}
            self.pc = {"ms": round(ms, 1), "fps": round(fps, 1), "votos": votos}

    # -- un evento de la placa --
    def procesar(self, ev, dispositivo="placa"):
        tipo = ev.get("ev")
        ahora = time.time()
        with self.lock:
            self.t_ultimo = ahora
            if self.modo_pc and tipo in ("pred", "letra", "palabra", "borrar"):
                # la placa sigue reconociendo con su modelo (se muestra aparte); el dictado es el del PC.
                # Boton BOOT: corto (la placa manda "palabra") = registrar; largo ("borrar") = borrar letra.
                if tipo == "pred":
                    self.placa_pred = {"l": ev.get("l", ""), "c": float(ev.get("c", 0)), "ok": int(ev.get("ok", 0)),
                                       "ms": float(ev.get("ms", 0))}
                elif tipo == "letra":
                    self.placa_palabra = str(ev.get("palabra", self.placa_palabra))
                elif tipo == "palabra":
                    self.placa_palabra = ""
                    if ahora - self._enter_desde_app > 1.5:     # vino del boton BOOT, no de la app
                        self._registrar(self.palabra)
                elif tipo == "borrar":
                    self.placa_palabra = str(ev.get("palabra", ""))
                    if ahora - self._borrar_desde_app > 1.5:
                        self.palabra = self.palabra[:-1]
                return
            if tipo == "pred":
                self.pred = {"l": ev.get("l", ""), "c": float(ev.get("c", 0)), "ok": int(ev.get("ok", 0)),
                             "ms": float(ev.get("ms", 0)), "d": float(ev.get("d", 0))}
            elif tipo == "letra":
                letra = str(ev.get("l", ""))
                self.palabra = str(ev.get("palabra", self.palabra + letra))
                self.letras.append({"l": letra, "c": round(float(ev.get("c", 0)), 2), "ts": ahora})
                del self.letras[:-12]
                self.db.execute("INSERT INTO letters VALUES (?,?,?,?)", (ahora, letra, float(ev.get("c", 0)), dispositivo))
                self.db.commit()
            elif tipo == "palabra":
                self._registrar(str(ev.get("p", "")))
            elif tipo == "borrar":
                self.palabra = str(ev.get("palabra", ""))
            elif tipo == "estado":
                self.pausa_placa = bool(ev.get("pausa", 0))
                self.sensores = {k: ev.get(k) for k in ("lux", "luz", "V", "mA", "mW", "ina", "ms", "fps", "total")}
                if self.modo_pc:
                    self.placa_palabra = str(ev.get("palabra", self.placa_palabra))
                    self.placa_pred.update({"fps": ev.get("fps"), "ms_cuadro": ev.get("ms")})
                else:
                    self.palabra = str(ev.get("palabra", self.palabra))
                    self.pausa = self.pausa_placa
            elif tipo == "pausa":
                self.pausa_placa = bool(ev.get("on", 0))
                if not self.modo_pc:
                    self.pausa = self.pausa_placa
            elif tipo == "info":
                self.info = ev
            elif tipo == "jpg":
                try:
                    datos = base64.b64decode(ev.get("b64", ""), validate=True)
                except (ValueError, TypeError):
                    datos = b""
                if datos[:2] == b"\xff\xd8":                 # empieza como un JPEG
                    with self.cond_video:
                        self.jpg = datos
                        self.jpg_n += 1
                        self.cond_video.notify_all()
            elif tipo == "img":
                try:
                    datos = bytes.fromhex(ev.get("hex", ""))
                    if len(datos) == ev.get("w", 96) * ev.get("h", 96):
                        self.imagen = (ahora, datos, int(ev.get("w", 96)), int(ev.get("h", 96)))
                        self.img_n += 1
                        self.img_cuadro = int(ev.get("n", self.img_n))
                        self.evento_img.set()
                except ValueError:
                    pass

    def texto(self, linea):
        with self.lock:
            self.t_ultimo = time.time()
            self.consola.append(linea)
            del self.consola[:-30]

    def resumen(self):
        r = self._resumen()
        if self.modo_pc and self.reconocedor:
            rc = self.reconocedor
            r["pausa"] = self.pausa_pc
            r["info"].update({"modelo": "PC · " + rc.meta.get("nombre", "mobilenetv2"), "n": len(rc.clases),
                              "clases": ",".join(rc.clases), "ventana": rc.cfg["ventana"], "votos": rc.cfg["votos"],
                              "autotest": 1, "autotest_dif": 0, "arena_usada": 0})
            r["sensores"] = {**(r["sensores"] or {}), "ms": self.pc.get("ms"), "fps": self.pc.get("fps")}
            r["reconoce"] = "pc"
            r["votos_lider"] = self.pc.get("votos", 0)
            with self.lock:
                r["placa"] = {"modelo": self.info.get("modelo"), "pred": dict(self.placa_pred), "palabra": self.placa_palabra,
                              "pausa": self.pausa_placa}
        else:
            r["reconoce"] = "placa"
        return r

    def _resumen(self):
        with self.lock:
            return {
                "conectado": self.conectado and time.time() - self.t_ultimo < 5,
                "puerto": self.puerto,
                "info": {k: self.info.get(k) for k in ("modelo", "n", "clases", "autotest", "autotest_dif", "arena_usada",
                                                       "cam", "oled", "bh", "ina", "ventana", "votos", "rot", "espejo", "video", "pc")},
                "pred": self.pred,
                "palabra": self.palabra,
                "sugerencias": self.diccionario.suggest(self.palabra, 4),
                "dictado": self.dictado[-60:],
                "total_palabras": len(self.dictado),
                "letras": self.letras[::-1][:10],
                "sensores": dict(self.sensores),
                "pausa": self.pausa,
                "camara": {"n": self.jpg_n, "hd": True},
                "captura": dict(self.captura),
                "vivo": self.vivo_deseado,
                "consola": self.consola[-6:],
            }


# ---------------------------------------------------------------------------
#  Placa real por USB
# ---------------------------------------------------------------------------
class PlacaSerie:
    def __init__(self, estado, puerto=None, baudios=115200):
        self.estado = estado
        self.puerto_fijo = puerto
        self.baudios = baudios
        self.ser = None
        self.lock_tx = threading.Lock()
        threading.Thread(target=self._bucle, daemon=True).start()

    @staticmethod
    def buscar_puerto():
        from serial.tools import list_ports
        puertos = list(list_ports.comports())
        for p in puertos:
            if p.vid == ESPRESSIF_VID:
                return p.device
        for p in puertos:
            d = f"{p.description} {p.manufacturer or ''}".lower()
            if "esp32" in d or "jtag" in d or "xiao" in d or "espressif" in d:
                return p.device
        return puertos[0].device if len(puertos) == 1 else None

    def _abrir(self):
        import serial
        puerto = self.puerto_fijo or self.buscar_puerto()
        if not puerto:
            return False
        s = serial.Serial()
        s.port, s.baudrate, s.timeout = puerto, self.baudios, 0.2
        s.dtr, s.rts = True, False          # asi la placa no se reinicia al abrir el puerto
        s.open()
        self.ser = s
        with self.estado.lock:
            self.estado.conectado, self.estado.puerto = True, puerto
        self.enviar("i")                     # que mande la info del modelo
        return True

    def _bucle(self):
        buf = b""
        while True:
            try:
                if self.ser is None and not self._abrir():
                    time.sleep(2)
                    continue
                trozo = self.ser.read(4096)
                if not trozo:
                    continue
                buf += trozo
                while b"\n" in buf:
                    linea, buf = buf.split(b"\n", 1)
                    linea = linea.decode("utf-8", errors="replace").strip()
                    if linea.startswith("@{"):
                        try:
                            self.estado.procesar(json.loads(linea[1:]))
                        except json.JSONDecodeError:
                            pass
                    elif linea:
                        self.estado.texto(linea)
            except Exception as e:           # placa desconectada, puerto ocupado, etc.
                self.estado.texto(f"[app] sin conexion con la placa: {e}")
                with self.estado.lock:
                    self.estado.conectado = False
                try:
                    if self.ser:
                        self.ser.close()
                except Exception:
                    pass
                self.ser, buf = None, b""
                time.sleep(2)

    def enviar(self, comando):
        """comando: '' = Enter; '<' borrar letra; 'x' borrar palabra; 'p' pausa; 'v' una imagen; 'o' video en vivo (renovar cada ~2 s); 'f' parar video; 'i' info."""
        with self.lock_tx:
            if self.ser is None:
                return False
            try:
                self.ser.write((comando + "\n").encode())
                return True
            except Exception:
                return False


# ---------------------------------------------------------------------------
#  Placa simulada (--demo): deletrea palabras y espera tu Enter
# ---------------------------------------------------------------------------
class PlacaDemo:
    PALABRAS = ["CAMA", "PERRO", "LUNA", "AMOR", "LIBRO", "AULA", "BIEN", "TIERRA", "PAPA", "CUENTA"]

    def __init__(self, estado, fps=2.6):
        self.estado = estado
        self.fps = fps
        self.cola = []
        self.vivo_hasta = 0.0
        self.n_video = 0
        self.rot, self.espejo = 90, 0
        threading.Thread(target=self._video, daemon=True).start()
        self.pausa = False
        self.palabra = ""
        self.total = 0
        self.lux = 330.0
        self.lock = threading.Lock()
        with estado.lock:
            estado.conectado, estado.puerto = True, "DEMO"
        estado.procesar({"ev": "info", **self._info()})
        threading.Thread(target=self._bucle, daemon=True).start()

    def _info(self):
        return {"modelo": "demo (simulador)", "n": 21, "clases": ",".join(LETRAS_ESTATICAS), "autotest": 1, "autotest_dif": 0,
                "arena_usada": 0, "cam": 1, "oled": 1, "bh": 1, "ina": 1, "ventana": 8, "votos": 5,
                "rot": getattr(self, "rot", 90), "espejo": getattr(self, "espejo", 0), "video": 240}

    def _video(self):
        """video HD falso (~10 cuadros/s) mientras la app lo pida con 'h'"""
        k = 0
        while True:
            if time.time() < self.vivo_hasta:
                k += 1
                self.estado.procesar({"ev": "jpg", "n": k, "w": 240, "h": 240,
                                      "b64": base64.b64encode(jpeg_demo(k, self.rot, self.espejo)).decode()}, "demo")
            time.sleep(0.1)

    def enviar(self, comando):
        if comando == "h":                   # el video va en su propio hilo (como en la placa)
            self.vivo_hasta = time.time() + 6
            return True
        with self.lock:
            self.cola.append(comando)
        return True

    def _comandos(self):
        with self.lock:
            cola, self.cola = self.cola, []
        for c in cola:
            if c == "":
                if self.palabra:
                    self.total += 1
                    self.estado.procesar({"ev": "palabra", "p": self.palabra, "total": self.total}, "demo")
                    self.palabra = ""
            elif c == "<":
                self.palabra = self.palabra[:-1]
                self.estado.procesar({"ev": "borrar", "palabra": self.palabra}, "demo")
            elif c == "x":
                self.palabra = ""
                self.estado.procesar({"ev": "borrar", "palabra": ""}, "demo")
            elif c == "p":
                self.pausa = not self.pausa
                self.estado.procesar({"ev": "pausa", "on": int(self.pausa)}, "demo")
            elif c == "v":
                self._cuadro()
            elif c == "o":
                self.vivo_hasta = time.time() + 6
            elif c == "h":
                self.vivo_hasta = time.time() + 6
            elif c == "f":
                self.vivo_hasta = 0.0
            elif c in ("r", "m"):
                if c == "r":
                    self.rot = (self.rot + 90) % 360
                else:
                    self.espejo = 1 - self.espejo
                self.estado.procesar({"ev": "info", **self._info()}, "demo")

    def _cuadro(self):
        """cuadro falso de 96x96: un degradado con un 'ovalo' (la mano) que se mueve"""
        self.n_video += 1
        cx, cy = 44 + 8 * math.sin(self.n_video / 4), 52
        datos = bytearray(96 * 96)
        for y in range(96):
            for x in range(96):
                d = ((x - cx) / 26) ** 2 + ((y - cy) / 34) ** 2
                datos[y * 96 + x] = max(0, min(255, int(60 + y * 0.5 + 130 * math.exp(-d * 1.6) + random.randint(-10, 10))))
        self.estado.procesar({"ev": "img", "w": 96, "h": 96, "n": self.n_video, "hex": bytes(datos).hex()}, "demo")

    def _bucle(self):
        dt = 1.0 / self.fps
        t_estado = 0
        while True:
            objetivo = random.choice(self.PALABRAS)
            for letra in objetivo:
                for k in range(9):                      # ~9 cuadros con la mano quieta
                    self._comandos()
                    while self.pausa:
                        time.sleep(0.2)
                        self._comandos()
                    ruido = random.random() < 0.15
                    l = random.choice(LETRAS_ESTATICAS) if ruido else letra
                    c = random.uniform(0.35, 0.6) if ruido else random.uniform(0.75, 0.97)
                    self.estado.procesar({"ev": "pred", "l": l, "c": round(c, 2), "ok": int(c >= 0.6), "ms": 350, "d": 44.0}, "demo")
                    if time.time() < self.vivo_hasta:
                        self._cuadro()
                    if k == 5:
                        self.palabra += letra
                        self.estado.procesar({"ev": "letra", "l": letra, "c": round(random.uniform(0.8, 0.95), 2),
                                              "palabra": self.palabra}, "demo")
                    if time.time() - t_estado > 1:
                        self.lux = max(20.0, min(2600.0, self.lux * random.uniform(0.9, 1.1)))
                        luz = "poca" if self.lux < 100 else "mucha" if self.lux > 2000 else "ok"
                        self.estado.procesar({"ev": "estado", "palabra": self.palabra, "pausa": int(self.pausa),
                                              "lux": round(self.lux, 1), "luz": luz, "V": 5.02, "mA": round(random.uniform(150, 190), 1),
                                              "mW": 850, "ina": 1, "ms": 350, "fps": self.fps, "total": self.total}, "demo")
                        t_estado = time.time()
                    time.sleep(dt)
                for _ in range(3):                      # baja la mano entre letras
                    self.estado.procesar({"ev": "pred", "l": random.choice(LETRAS_ESTATICAS), "c": 0.3, "ok": 0, "ms": 350, "d": 31.0}, "demo")
                    if time.time() < self.vivo_hasta:
                        self._cuadro()
                    self._comandos()
                    time.sleep(dt)
            t0 = time.time()                             # espera tu Enter (maximo 12 s)
            while self.palabra and time.time() - t0 < 12:
                self._comandos()
                if time.time() < self.vivo_hasta:
                    self._cuadro()
                time.sleep(0.35)
            if self.palabra:
                self.enviar("")
                self._comandos()


def jpeg_demo(k, rot=0, espejo=0):
    """cuadro de 240x240 en gris para el simulador (necesita Pillow; sin Pillow, un cuadro liso)"""
    try:
        from PIL import Image, ImageDraw, ImageFilter
    except ImportError:
        return base64.b64decode(JPEG_LISO)
    import io
    im = Image.new("L", (240, 240), 70)
    d = ImageDraw.Draw(im)
    for y in range(240):
        d.line([(0, y), (240, y)], fill=60 + y // 4)
    cx = 120 + int(30 * math.sin(k / 6))
    d.ellipse([cx - 45, 70, cx + 45, 200], fill=190)                 # "palma"
    for i in range(4):
        d.rounded_rectangle([cx - 44 + i * 23, 20 + abs(i - 1.5) * 10, cx - 28 + i * 23, 110], 8, fill=200)
    d.text((8, 8), "DEMO", fill=230)
    im = im.filter(ImageFilter.GaussianBlur(1.2)).rotate(-rot, expand=False)
    if espejo:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return b.getvalue()


JPEG_LISO = ("/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwzOko+MzZGNywtQFdBRkxO"
             "UlNSMj5aYVpQYEpRUk//wAALCADwAPABAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF"
             "BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
             "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi"
             "4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEBAAA/AMiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii"
             "iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiv/2Q==")


# ---------------------------------------------------------------------------
#  Captura del dataset propio desde la pagina (misma placa, mismo recorte que usa la red)
# ---------------------------------------------------------------------------
def contar_capturas(persona, carpeta=None):
    carpeta = carpeta or DATASET
    base = os.path.join(carpeta, persona)
    return {c: len([f for f in os.listdir(os.path.join(base, c)) if f.lower().endswith(".png")])
            if os.path.isdir(os.path.join(base, c)) else 0 for c in CLASES_CAPTURA}


class Capturador:
    def __init__(self, estado, placa, carpeta=None):
        self.estado, self.placa, self.carpeta = estado, placa, carpeta or DATASET
        self.parar = threading.Event()
        self.ultima = None                       # (bytes 96x96) de la ultima foto guardada

    def _msg(self, **k):
        with self.estado.lock:
            self.estado.captura.update(k)

    def iniciar(self, persona, letra, n, mano, notas, pausa):
        if self.estado.captura["activa"]:
            return "ya hay una captura en curso"
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", persona or ""):
            return "persona: usa un codigo como P01 (letras, numeros, - o _)"
        if letra not in CLASES_CAPTURA:
            return "letra no valida"
        if not self.estado.conectado:
            return "no hay placa conectada"
        if self.estado.pausa and not self.estado.modo_pc:
            return "quita la pausa (P): en pausa la placa no toma cuadros"
        self.parar.clear()
        self._msg(activa=True, persona=persona, letra=letra, hechas=0, n=n, msg="preparate...", error="")
        threading.Thread(target=self._correr, args=(persona, letra, n, mano, notas, pausa), daemon=True).start()
        return ""

    def _imagen_nueva(self, despues_de, espera=3.0):
        """pide 'v' hasta recibir un cuadro de la placa posterior a 'despues_de'.
        En modo PC la placa esta en pausa: se usa el video HD reducido a 96x96 (igual que lo ve el modelo del PC)."""
        fin = time.time() + espera
        if self.estado.modo_pc:
            import reconocedor_pc
            est = self.estado
            with est.cond_video:
                est.cond_video.wait_for(lambda: est.jpg_n > despues_de or self.parar.is_set(), timeout=espera)
                n, datos = est.jpg_n, est.jpg
            if datos is None or n <= despues_de:
                return None, despues_de
            return (time.time(), reconocedor_pc.a_96(datos).tobytes(), 96, 96), n
        while time.time() < fin and not self.parar.is_set():
            self.estado.evento_img.clear()
            self.placa.enviar("v")
            self.estado.evento_img.wait(timeout=1.0)
            with self.estado.lock:
                img, n = self.estado.imagen, self.estado.img_cuadro
            if img and n > despues_de:
                return img, n
            time.sleep(0.08)
        return None, despues_de

    def _correr(self, persona, letra, n, mano, notas, pausa):
        try:
            for k in (3, 2, 1):
                if self.parar.is_set():
                    break
                self._msg(msg=str(k))
                time.sleep(0.8)
            carpeta = os.path.join(self.carpeta, persona, letra)
            os.makedirs(carpeta, exist_ok=True)
            etiquetas = os.path.join(self.carpeta, "labels.csv")
            nuevo = not os.path.exists(etiquetas)
            usados = {f for f in os.listdir(carpeta)}
            idx = 1
            _, ultimo = self._imagen_nueva(-1)                 # la primera puede ser vieja: se descarta
            hechas = 0
            with open(etiquetas, "a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if nuevo:
                    w.writerow(["archivo", "persona", "letra", "mano", "fecha", "lux", "notas"])
                while hechas < n and not self.parar.is_set():
                    img, ultimo = self._imagen_nueva(ultimo)
                    if img is None:
                        if self.parar.is_set():
                            break
                        self._msg(error="la placa no manda imagenes: revisa la conexion")
                        break
                    _, datos, iw, ih = img
                    while f"{persona}_{letra}_{idx:03d}.png" in usados:
                        idx += 1
                    nombre = f"{persona}_{letra}_{idx:03d}.png"
                    usados.add(nombre)
                    with open(os.path.join(carpeta, nombre), "wb") as fo:
                        fo.write(png_gris(datos, iw, ih, 1))
                    lux = (self.estado.sensores or {}).get("lux")
                    w.writerow([f"{persona}/{letra}/{nombre}", persona, letra, mano,
                                datetime.now().isoformat(timespec="seconds"), "" if lux is None else lux, notas])
                    fh.flush()
                    self.ultima = (datos, iw, ih)
                    hechas += 1
                    self._msg(hechas=hechas, msg=f"{hechas}/{n}")
                    time.sleep(pausa)
            self._msg(msg="detenida" if self.parar.is_set() else "lista")
        except OSError as e:
            self._msg(error=f"no pude guardar: {e}")
        finally:
            if self.estado.modo_pc:                             # lo que se colo al dictado mientras tanto
                self.estado.comando_pc("limpiar")
            else:
                self.placa.enviar("x")
            self._msg(activa=False)


# ---------------------------------------------------------------------------
#  PNG en escala de grises sin librerias externas
# ---------------------------------------------------------------------------
def png_gris(datos, w, h, escala=3):
    filas = []
    for y in range(h):
        fila = datos[y * w:(y + 1) * w]
        fila = bytes(b for b in fila for _ in range(escala))
        filas.extend([b"\x00" + fila] * escala)
    crudo = b"".join(filas)

    def bloque(tipo, contenido):
        return struct.pack(">I", len(contenido)) + tipo + contenido + struct.pack(">I", zlib.crc32(tipo + contenido) & 0xFFFFFFFF)

    cab = struct.pack(">IIBBBBB", w * escala, h * escala, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + bloque(b"IHDR", cab) + bloque(b"IDAT", zlib.compress(crudo, 6)) + bloque(b"IEND", b"")


# ---------------------------------------------------------------------------
#  Servidor web
# ---------------------------------------------------------------------------
COMANDOS = {"enter": "", "borrar": "<", "limpiar": "x", "pausa": "p", "info": "i", "girar": "r", "espejo": "m", "orientacion": "z"}


def crear_app(estado, placa, carpeta_dataset=None):
    app = Flask(__name__)
    capturador = Capturador(estado, placa, carpeta_dataset)

    def pagina(nombre):
        # se lee del disco en cada peticion: puedes editar web/*.html y recargar sin reiniciar la app
        with open(os.path.join(HERE, "web", nombre), encoding="utf-8") as fh:
            return Response(fh.read(), mimetype="text/html", headers={"Cache-Control": "no-store"})

    @app.get("/")
    def inicio():
        return pagina("index.html")

    @app.get("/captura")
    def captura():
        return pagina("captura.html")

    @app.get("/api/video.mjpg")
    def api_video():
        """video HD en vivo (MJPEG): el navegador lo muestra con un simple <img>"""
        def cuadros():
            ultimo = -1
            while True:
                with estado.cond_video:
                    estado.cond_video.wait_for(lambda: estado.jpg_n != ultimo, timeout=10)
                    n, datos = estado.jpg_n, estado.jpg
                if datos is None or n == ultimo:
                    continue
                ultimo = n
                yield (b"--cuadro\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(datos)).encode()
                       + b"\r\n\r\n" + datos + b"\r\n")
        return Response(cuadros(), mimetype="multipart/x-mixed-replace; boundary=cuadro",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/frame.jpg")
    def api_frame_jpg():
        with estado.cond_video:
            datos = estado.jpg
        if not datos:
            return Response(status=204)
        return Response(datos, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/captura/resumen")
    def api_captura_resumen():
        persona = request.args.get("persona", "")
        personas = sorted(d for d in os.listdir(capturador.carpeta)
                          if os.path.isdir(os.path.join(capturador.carpeta, d))) if os.path.isdir(capturador.carpeta) else []
        cuenta = contar_capturas(persona, capturador.carpeta) if re.fullmatch(r"[A-Za-z0-9_-]{1,20}", persona) else {}
        return jsonify(personas=personas, cuenta=cuenta, clases=CLASES_CAPTURA, carpeta=capturador.carpeta)

    @app.post("/api/captura/iniciar")
    def api_captura_iniciar():
        j = request.get_json(silent=True) or {}
        try:
            n = max(1, min(100, int(j.get("n", 18))))
            pausa = max(0.2, min(3.0, float(j.get("pausa", 0.5))))
        except (TypeError, ValueError):
            return jsonify(ok=False, error="numero no valido"), 400
        mano = "izquierda" if j.get("mano") == "izquierda" else "derecha"
        notas = str(j.get("notas", ""))[:120].replace("\n", " ")
        err = capturador.iniciar(str(j.get("persona", "")).strip().upper(), str(j.get("letra", "")).upper(), n, mano, notas, pausa)
        return (jsonify(ok=False, error=err), 400) if err else jsonify(ok=True)

    @app.post("/api/captura/parar")
    def api_captura_parar():
        capturador.parar.set()
        return jsonify(ok=True)

    @app.get("/api/captura/ultima.png")
    def api_captura_ultima():
        if not capturador.ultima:
            return Response(status=204)
        datos, w, h = capturador.ultima
        return Response(png_gris(datos, w, h, 1), mimetype="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/estado")
    def api_estado():
        estado.t_cliente = time.time()
        return jsonify(estado.resumen())

    @app.post("/api/vivo/<modo>")
    def api_vivo(modo):
        encender = modo == "on"
        estado.vivo_deseado = encender
        if not encender:
            placa.enviar("f")
        return jsonify(ok=True, vivo=encender)

    @app.get("/api/frame.png")
    def api_frame():
        """ultimo cuadro recibido (no le pide nada a la placa: el video llega solo con 'o')"""
        with estado.lock:
            img = estado.imagen
        if not img:
            return Response(status=204)
        _, datos, w, h = img
        return Response(png_gris(datos, w, h, 1), mimetype="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/cmd/<accion>")
    def api_cmd(accion):
        if accion not in COMANDOS:
            return jsonify(ok=False, error="comando desconocido"), 400
        if estado.modo_pc and accion in ("enter", "borrar", "limpiar", "pausa"):
            estado.comando_pc(accion)                       # el dictado del PC
            if accion == "enter":
                estado._enter_desde_app = time.time()
            elif accion in ("borrar", "limpiar"):
                estado._borrar_desde_app = time.time()
            placa.enviar(COMANDOS[accion])                  # y la placa hace lo mismo con su palabra (OLED)
            return jsonify(ok=True)
        return jsonify(ok=placa.enviar(COMANDOS[accion]))

    @app.get("/api/camara.png")
    def api_camara():
        estado.evento_img.clear()
        placa.enviar("v")
        estado.evento_img.wait(timeout=3)
        with estado.lock:
            img = estado.imagen
        if not img:
            return jsonify(ok=False, error="la placa no mando imagen"), 504
        _, datos, w, h = img
        return Response(png_gris(datos, w, h), mimetype="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/dictado.txt")
    def api_texto():
        with estado.lock:
            texto = " ".join(estado.dictado)
        return Response(texto + "\n", mimetype="text/plain; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=dictado.txt"})

    @app.post("/api/nuevo")
    def api_nuevo():
        with estado.lock:
            estado.dictado.clear()
        return jsonify(ok=True)

    def mantener_video():
        """renueva el video HD cada 2 s: si hay una pagina abierta o si el PC esta reconociendo"""
        while True:
            if estado.modo_pc or (estado.vivo_deseado and time.time() - estado.t_cliente < 4):
                placa.enviar("h")
            time.sleep(2)

    threading.Thread(target=mantener_video, daemon=True).start()
    return app



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puerto", default=None, help="p. ej. COM5 (si no, se busca sola)")
    ap.add_argument("--demo", action="store_true", help="sin placa: simulador")
    ap.add_argument("--web", type=int, default=5000, help="puerto de la pagina (por defecto 5000)")
    ap.add_argument("--dataset", default=DATASET, help="carpeta donde se guarda la captura (por defecto ../../dataset_propio)")
    ap.add_argument("--reconoce", choices=["auto", "pc", "placa"], default="auto",
                    help="quien reconoce las letras: pc = modelo grande (modelo/signbridge_pc.onnx); auto = pc si esta disponible")
    ap.add_argument("--ventana", type=int, default=8, help="(modo pc) cuadros de la ventana de votacion")
    ap.add_argument("--votos", type=int, default=5, help="(modo pc) votos minimos para aceptar una letra")
    ap.add_argument("--conf", type=float, default=0.55, help="(modo pc) confianza media minima de la letra ganadora")
    a = ap.parse_args()
    estado = Estado(os.path.join(HERE, "signbridge.db"), os.path.join(HERE, "dictado.txt"),
                    Dictionary.from_file(os.path.join(HERE, "words_es.txt")))
    if a.demo:
        placa = PlacaDemo(estado)
    else:
        try:
            import serial  # noqa: F401
        except ImportError:
            raise SystemExit("Falta pyserial: pip install pyserial")
        placa = PlacaSerie(estado, a.puerto)
    print(f"SignBridge dictado: abre http://127.0.0.1:{a.web}   ({'DEMO' if a.demo else 'placa por USB'})")
    if a.reconoce != "placa":
        import reconocedor_pc
        motivo = reconocedor_pc.disponible()
        if motivo:
            print(f"Reconoce: la placa ({motivo})")
            if a.reconoce == "pc":
                raise SystemExit("No se puede usar el modelo del PC: " + motivo)
        else:
            estado.reconocedor = reconocedor_pc.ReconocedorPC(estado, ventana=a.ventana, votos=a.votos, conf_media=a.conf,
                                                              enviar_placa=placa.enviar)
            estado.modo_pc = True
            print(f"Reconocen los dos: la placa (su modelo, en la OLED) y el PC ({estado.reconocedor.meta.get('nombre')}, "
                  f"{len(estado.reconocedor.clases)} clases) para la pagina y el dictado.")
    print(f"Captura del dataset: http://127.0.0.1:{a.web}/captura   (se guarda en {a.dataset})")
    crear_app(estado, placa, a.dataset).run(host="127.0.0.1", port=a.web, threaded=True)


if __name__ == "__main__":
    main()
