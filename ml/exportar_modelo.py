#!/usr/bin/env python3
"""Convierte un modelo INT8 (.tflite) en los dos archivos que usa el firmware 11_signbridge:

  model_data.h   -> el modelo como arreglo de C
  modelo_info.h  -> etiquetas, cuantizacion (tabla pixel -> int8), tipo de reduccion y un autotest
                    (una imagen 96x96 y la salida que calculo TensorFlow Lite Micro en el PC)

Uso:
  python exportar_modelo.py --modelo runs/x/model_int8.tflite --etiquetas runs/x/labels.txt \
         --reduccion box --sketch ../11_signbridge [--imagen foto.png] [--nombre kaggle21]

--reduccion debe ser la MISMA que se uso al entrenar (box o bilinear).
Requisitos: numpy, pillow, tensorflow (o tflite-runtime) y, opcional, tflite-micro (pip install tflite-micro).
"""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

LADO = 96


def interprete_tflite(modelo_bytes):
    try:
        import tensorflow as tf
        it = tf.lite.Interpreter(model_content=modelo_bytes,
                                 experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    except Exception:                                   # tflite-runtime u otra version
        from tflite_runtime.interpreter import Interpreter
        it = Interpreter(model_content=modelo_bytes)
    it.allocate_tensors()
    return it


def tabla_entrada(escala, cero):
    """pixel 0..255 -> int8, con la misma cuenta que el entrenamiento (float32, redondeo par)."""
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(np.round(x / escala + cero), -128, 127).astype(np.int8)


def salida_chirale(modelo_bytes, q, binario):
    """Salida int8 con el TFLM de la libreria Chirale compilado para el PC (identico a la ESP32)."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        m, x = Path(d) / "m.tflite", Path(d) / "x.bin"
        m.write_bytes(modelo_bytes)
        x.write_bytes(np.asarray(q, np.int8).tobytes())
        r = subprocess.run([binario, str(m), str(x)], capture_output=True, text=True, check=True)
    return np.array([int(t) for t in r.stdout.split()], dtype=np.int8)


def salida_tflm(modelo_bytes, q):
    """Salida int8 con TensorFlow Lite Micro (pip install tflite-micro). None si no esta instalado."""
    try:
        from tflite_micro.python.tflite_micro import runtime
    except ImportError:
        return None
    it = runtime.Interpreter.from_bytes(modelo_bytes)
    it.set_input(q.reshape(1, LADO, LADO, 1), 0)
    it.invoke()
    return np.array(it.get_output(0)).reshape(-1).astype(np.int8)


def salida_tflite(it, q):
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(i["index"], q.reshape(1, LADO, LADO, 1))
    it.invoke()
    return it.get_tensor(o["index"])[0].astype(np.int8)


def lista_c(v, por_linea=16):
    v = [int(t) for t in np.asarray(v).ravel()]
    return ",\n  ".join(", ".join(str(t) for t in v[k:k + por_linea]) for k in range(0, len(v), por_linea))


def exportar(modelo, etiquetas, reduccion, sketch, imagen=None, pixeles=None, nombre=None, tflm_host=None):
    """imagen: ruta a una foto (se recorta el cuadrado central y se reduce a 96x96 como en la placa);
    pixeles: arreglo 96x96 uint8 ya preparado. Devuelve un dict con el resumen."""
    modelo_bytes = Path(modelo).read_bytes()
    clases = [l.strip() for l in Path(etiquetas).read_text(encoding="utf-8").splitlines() if l.strip()]
    it = interprete_tflite(modelo_bytes)
    d_in, d_out = it.get_input_details()[0], it.get_output_details()[0]
    assert d_in["dtype"] == np.int8 and tuple(d_in["shape"]) == (1, LADO, LADO, 1), f"entrada inesperada {d_in['shape']} {d_in['dtype']}"
    assert d_out["dtype"] == np.int8 and d_out["shape"][-1] == len(clases), \
        f"la salida tiene {d_out['shape'][-1]} clases y labels.txt {len(clases)}"
    s_in, z_in = d_in["quantization"]
    s_out, z_out = d_out["quantization"]
    lut = tabla_entrada(s_in, z_in)

    if pixeles is None:
        if imagen:
            im = Image.open(imagen).convert("L")
            w, h = im.size
            lado = min(w, h)
            im = im.crop(((w - lado) // 2, (h - lado) // 2, (w - lado) // 2 + lado, (h - lado) // 2 + lado))
            pixeles = np.asarray(im.resize((LADO, LADO), Image.BOX if reduccion == "box" else Image.BILINEAR))
        else:
            pixeles = np.full((LADO, LADO), 128, np.uint8)
    pixeles = np.asarray(pixeles, dtype=np.uint8).reshape(LADO, LADO)
    q = lut[pixeles]
    tflm_host = tflm_host or os.environ.get("SIGNBRIDGE_TFLM_HOST")
    esperado, motor, exacto = None, "", 0
    if tflm_host and Path(tflm_host).exists():
        esperado, motor, exacto = salida_chirale(modelo_bytes, q, tflm_host), "Chirale TFLM (igual que la placa)", 1
    if esperado is None:
        esperado, motor = salida_tflm(modelo_bytes, q), "TFLite Micro (pip)"
    if esperado is None:
        esperado, motor = salida_tflite(it, q), "TFLite (kernels de referencia)"
    top = int(np.argmax(esperado))

    sketch = Path(sketch)
    sketch.mkdir(parents=True, exist_ok=True)
    filas = ",\n  ".join(", ".join(f"0x{b:02x}" for b in modelo_bytes[i:i + 12]) for i in range(0, len(modelo_bytes), 12))
    (sketch / "model_data.h").write_text(
        f"// Generado por exportar_modelo.py a partir de {os.path.basename(modelo)}\n#pragma once\n"
        f"alignas(16) const unsigned char signbridge_model[] = {{\n  {filas}\n}};\n"
        f"const unsigned int signbridge_model_len = {len(modelo_bytes)};\n", encoding="utf-8")

    nombre = nombre or Path(modelo).parent.name
    info = [
        f"// Generado por exportar_modelo.py a partir de {os.path.basename(modelo)}. No editar a mano.",
        "#pragma once", "#include <stdint.h>", "",
        f'#define MODELO_NOMBRE "{nombre}"',
        f"#define N_CLASSES {len(clases)}",
        "static const char* const CLASS_LABELS[N_CLASSES] = {" + ", ".join(f'"{c}"' for c in clases) + "};",
        "",
        "// Preprocesado (debe ser el mismo del entrenamiento): cuadrado central -> 96x96",
        f"#define PREPROC_BILINEAL {1 if reduccion == 'bilinear' else 0}   // 0 = BOX, 1 = BILINEAR",
        "",
        f"// Cuantizacion: entrada q = round(pixel/255/{s_in:.10g} + {int(z_in)}) (tabla de 256 valores)",
        "static const int8_t INPUT_LUT[256] = {\n  " + lista_c(lut) + "\n};",
        f"static const float OUTPUT_SCALE = {s_out:.10g}f;",
        f"static const int OUTPUT_ZERO_POINT = {int(z_out)};",
        "",
        f"// Autotest: salida esperada calculada en el PC con {motor}",
        "#define TIENE_AUTOTEST 1",
        f"#define AUTOTEST_EXACTO {exacto}   // 1 = mismo TFLM que la placa: deben coincidir casi exacto; 0 = solo la clase",
        f"static const int TEST_TOP = {top};   // {clases[top]}",
        "static const int8_t TEST_EXPECTED[N_CLASSES] = {" + ", ".join(str(int(t)) for t in esperado) + "};",
        "static const uint8_t TEST_PIXELS[96 * 96] = {\n  " + lista_c(pixeles) + "\n};",
        "",
    ]
    (sketch / "modelo_info.h").write_text("\n".join(info), encoding="utf-8")
    return {"clases": clases, "top": clases[top], "motor": motor, "kb": len(modelo_bytes) / 1024,
            "esperado": esperado.tolist(), "tflite_ref": salida_tflite(it, q).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--etiquetas", required=True)
    ap.add_argument("--reduccion", choices=["box", "bilinear"], required=True)
    ap.add_argument("--sketch", default=str(Path(__file__).resolve().parent.parent / "11_signbridge"))
    ap.add_argument("--imagen", default=None, help="foto para el autotest (opcional)")
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--tflm-host", default=None, help="binario tflm_host (TFLM de Chirale compilado en el PC), opcional")
    a = ap.parse_args()
    r = exportar(a.modelo, a.etiquetas, a.reduccion, a.sketch, a.imagen, nombre=a.nombre, tflm_host=a.tflm_host)
    print(f"Listo: {len(r['clases'])} clases ({''.join(r['clases'])}), modelo {r['kb']:.1f} KB, "
          f"autotest -> {r['top']} (calculado con {r['motor']})")
    print("Archivos escritos en", Path(a.sketch).resolve())


if __name__ == "__main__":
    main()
