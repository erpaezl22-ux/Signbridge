#!/usr/bin/env python3
"""Captura el DATASET PROPIO con la misma placa y el mismo preprocesado que usa el reconocimiento.

La placa (firmware 11_signbridge) ya recorta y reduce cada cuadro a 96x96 en gris; este script le
pide esa imagen por USB (comando 'v') y la guarda tal cual. Asi el entrenamiento ve exactamente lo
mismo que vera la red en la demo (misma camara, mismo recorte, misma reduccion).

Guarda en:  dataset_propio/<persona>/<letra>/<persona>_<letra>_001.png   + dataset_propio/labels.csv

Uso (cierra antes la app de dictado y el Monitor Serie: el puerto solo lo puede usar un programa):
  python capturar_dataset.py --persona P01                      # las 21 letras estaticas + NADA
  python capturar_dataset.py --persona P02 --letras A,B,C --n 25 --notas "fondo blanco, ventana"
  python capturar_dataset.py --persona P01 --puerto COM5

Consejos: 12 personas x 21 letras x ~18 fotos. Mueve un poco la mano entre fotos (distancia,
giro leve), cambia de fondo y de luz entre sesiones. NADA = sin mano / fondo solo / mano bajando.
Pide consentimiento por escrito; solo se fotografian manos; nada de menores de edad.
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ESTATICAS = "A,B,C,D,E,F,I,K,L,M,N,O,P,Q,R,T,U,V,W,X,Y"
ESPRESSIF_VID = 0x303A


def abrir_puerto(puerto):
    import serial
    from serial.tools import list_ports
    if not puerto:
        ps = list(list_ports.comports())
        cand = [p.device for p in ps if p.vid == ESPRESSIF_VID] or [p.device for p in ps if "jtag" in (p.description or "").lower()]
        if not cand and len(ps) == 1:
            cand = [ps[0].device]
        if not cand:
            sys.exit("No encontre la placa. Conectala o usa --puerto COMx. Puertos: " + ", ".join(p.device for p in ps))
        puerto = cand[0]
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = puerto, 115200, 0.2
    s.dtr, s.rts = True, False
    s.open()
    print("Placa en", puerto)
    return s


class Placa:
    def __init__(self, ser):
        self.ser, self.buf, self.lux = ser, b"", None

    def eventos(self, segundos):
        fin = time.time() + segundos
        while time.time() < fin:
            self.buf += self.ser.read(8192)
            while b"\n" in self.buf:
                linea, self.buf = self.buf.split(b"\n", 1)
                linea = linea.strip()
                if linea.startswith(b"@{"):
                    try:
                        ev = json.loads(linea[1:])
                    except json.JSONDecodeError:
                        continue
                    if ev.get("ev") == "estado":
                        self.lux = ev.get("lux")
                    yield ev

    def imagen(self, espera=3.0):
        self.ser.write(b"v\n")
        for ev in self.eventos(espera):
            if ev.get("ev") == "img":
                datos = bytes.fromhex(ev["hex"])
                if ev.get("lux") is not None:
                    self.lux = ev["lux"]
                return np.frombuffer(datos, np.uint8).reshape(ev["h"], ev["w"])
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persona", required=True, help="ID anonimo: P01, P02, ...")
    ap.add_argument("--letras", default=ESTATICAS + ",NADA")
    ap.add_argument("--n", type=int, default=18, help="fotos por letra")
    ap.add_argument("--pausa", type=float, default=0.6, help="segundos entre fotos (la placa saca ~2.5 cuadros/s)")
    ap.add_argument("--mano", choices=["derecha", "izquierda"], default="derecha")
    ap.add_argument("--notas", default="", help="fondo, luz, lugar...")
    ap.add_argument("--puerto", default=None)
    ap.add_argument("--salida", default=str(Path(__file__).resolve().parent.parent / "dataset_propio"))
    a = ap.parse_args()

    letras = [x.strip().upper() for x in a.letras.split(",") if x.strip()]
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    etiquetas = salida / "labels.csv"
    nuevo = not etiquetas.exists()
    placa = Placa(abrir_puerto(a.puerto))
    list(placa.eventos(1.5))                                  # descarta lo que venia en camino
    if placa.imagen() is None:
        sys.exit("La placa no responde al comando 'v'. ¿Esta cargado el firmware 11_signbridge?")

    total = 0
    with etiquetas.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if nuevo:
            w.writerow(["archivo", "persona", "letra", "mano", "fecha", "lux", "notas"])
        for letra in letras:
            carpeta = salida / a.persona / letra
            carpeta.mkdir(parents=True, exist_ok=True)
            texto = ("NADA: tu cara sin mano, el fondo, el torso o la mano bajando (haz varias rondas distintas)") if letra == "NADA" else f"haz la letra {letra}"
            r = input(f"\n{letra}: {texto} y pulsa Enter (s = saltar, q = terminar): ").strip().lower()
            if r == "q":
                break
            if r == "s":
                continue
            for k in (3, 2, 1):
                print(f"  {k}...", flush=True)
                time.sleep(0.7)
            placa.imagen()                                    # la primera puede ser vieja
            idx = len(list(carpeta.glob(f"{a.persona}_{letra}_*.png"))) + 1
            hechas = 0
            while hechas < a.n:
                img = placa.imagen()
                if img is None:
                    print("  sin imagen, reintento...")
                    continue
                nombre = f"{a.persona}_{letra}_{idx:03d}.png"
                Image.fromarray(img, "L").save(carpeta / nombre)
                w.writerow([f"{a.persona}/{letra}/{nombre}", a.persona, letra, a.mano,
                            datetime.now().isoformat(timespec="seconds"), placa.lux if placa.lux is not None else "", a.notas])
                fh.flush()
                idx += 1
                hechas += 1
                print(f"  {hechas}/{a.n}  (luz {placa.lux} lx)", end="\r", flush=True)
                time.sleep(a.pausa)
            total += hechas
            print(f"  {letra}: {hechas} fotos                     ")
    print(f"\nListo: {total} fotos en {salida / a.persona}")
    print("Para entrenar:  python entrenar.py --datos ../dataset_propio   (o junto al publico: --datos <kaggle> --datos ../dataset_propio)")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrumpido; lo ya guardado queda en la carpeta.")
