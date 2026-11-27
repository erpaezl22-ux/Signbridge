"""Comprueba que preproceso.h (C++ de la placa) da EXACTAMENTE los mismos pixeles que Pillow.
Uso (con g++ instalado):  g++ -O2 -o test_pre test_pre.cpp && python comparar_con_pillow.py"""
import subprocess
import numpy as np
from PIL import Image

rng = np.random.default_rng(7)
peor = 0
for (w, h) in [(320, 240), (250, 250), (640, 480), (240, 240), (96, 96)]:
    for bil in (0, 1):
        a = rng.integers(0, 256, (h, w), dtype=np.uint8)
        a.tofile("in.raw")
        subprocess.run(["./test_pre", str(w), str(h), str(bil), "in.raw", "out.raw"], check=True)
        mia = np.fromfile("out.raw", np.uint8).reshape(96, 96)
        s = min(w, h); x0, y0 = (w - s) // 2, (h - s) // 2
        ref = np.asarray(Image.fromarray(a, "L").crop((x0, y0, x0 + s, y0 + s)).resize((96, 96), Image.BILINEAR if bil else Image.BOX))
        peor = max(peor, int(np.abs(ref.astype(int) - mia.astype(int)).max()))
print("Diferencia maxima entre la placa (C++) y Pillow:", peor, "(0 = identico)")
