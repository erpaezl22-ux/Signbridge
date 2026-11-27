"""Simula la placa: manda predicciones por cuadro con ruido a /frame.
Uso:  python simulate.py --word VIDA --noise 0.15
"""
import argparse
import random
import time

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:5000")
ap.add_argument("--word", default="VIDA")
ap.add_argument("--noise", type=float, default=0.15, help="prob. de cuadro equivocado")
ap.add_argument("--fps", type=float, default=15)
ap.add_argument("--hold", type=int, default=14, help="cuadros por letra")
ap.add_argument("--release", type=int, default=7, help="cuadros sin mano entre letras")
a = ap.parse_args()
ALPHABET = "ABCDILOVWY"


def send(label, conf):
    requests.post(a.url + "/frame", json={"label": label, "conf": conf, "device": "sim"}, timeout=3)
    time.sleep(1 / a.fps)


for ch in a.word.upper():
    for _ in range(a.hold):
        if random.random() < a.noise:
            send(random.choice([c for c in ALPHABET if c != ch]), random.uniform(0.3, 0.6))
        else:
            send(ch, random.uniform(0.75, 0.98))
    for _ in range(a.release):
        send(None, 1.0)
print("enviado:", a.word.upper(), "- espera la pausa para que se cierre la palabra")
