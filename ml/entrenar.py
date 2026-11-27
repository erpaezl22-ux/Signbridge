#!/usr/bin/env python3
"""SignBridge - entrena el reconocedor de letras, lo cuantiza a INT8 y lo deja listo en el sketch.

Acepta uno o varios conjuntos de datos (--datos se puede repetir). Cada carpeta puede ser:
  * por CLASE   : <carpeta>/<letra>/*.jpg            (p. ej. el dataset publico de Kaggle)
  * por PERSONA : <carpeta>/<persona>/<letra>/*.png  (lo que guarda capturar_dataset.py: P01, P02, ...)
Se detecta solo. La clase "NADA" (sin mano) se usa si existe la carpeta.

Particion:
  * Si hay al menos 3 personas del dataset propio, el TEST son personas que el modelo nunca vio
    (lo correcto para el informe). El dataset publico, si se agrega, solo entrena.
  * Si solo hay dataset publico: bloques contiguos por letra (70/15/15). Es optimista: no sirve
    como resultado final, solo para tener un modelo funcionando.

Ejemplos:
  python entrenar.py --datos ../dataset_1.zip                        # 21 letras estaticas, dataset publico (Kaggle)
  python entrenar.py --datos ../dataset_propio                       # solo dataset propio (por persona)
  python entrenar.py --datos ../dataset_1.zip --datos ../dataset_propio   # publico + propio (test = personas propias)

Salida: runs/<nombre>/ (modelo, metricas, matriz de confusion) y, con --sketch, model_data.h y
modelo_info.h escritos directamente en la carpeta del firmware 11_signbridge.
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exportar_modelo  # noqa: E402

LADO = 96
ESTATICAS = list("ABCDEFIKLMNOPQRTUVWXY")      # 21 letras sin movimiento (sin G H J N~ S Z)
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
#  Datos
# ---------------------------------------------------------------------------
def cargar(ruta, reduccion):
    """Igual que la placa: gris -> cuadrado central -> 96x96 (Pillow BOX o BILINEAR)."""
    im = Image.open(ruta).convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    if im.size != (LADO, LADO):
        im = im.resize((LADO, LADO), Image.BOX if reduccion == "box" else Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def buscar_raiz(raiz, clases):
    """Baja por carpetas unicas (p. ej. archive/Todas/...) hasta encontrar letras o personas."""
    raiz = Path(raiz)
    while True:
        hijos = [p for p in raiz.iterdir() if p.is_dir()]
        if len(hijos) == 1 and hijos[0].name.upper() not in clases:
            raiz = hijos[0]
        else:
            return raiz


def descomprimir_si_zip(carpeta):
    """Si --datos es un .zip (p. ej. el que baja Kaggle), lo descomprime una vez al lado y usa esa carpeta."""
    p = Path(carpeta)
    if p.suffix.lower() != ".zip":
        return p
    destino = p.with_name(p.stem + "_extraido")
    if not destino.exists():
        import zipfile
        print(f"Descomprimiendo {p.name} en {destino} (solo la primera vez)...")
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.startswith("/") or ".." in Path(n).parts:
                    sys.exit(f"Ruta sospechosa dentro del zip: {n}")
            z.extractall(destino)
    return destino


def escanear(carpeta, clases):
    """Lista de (ruta, clase, persona, origen)."""
    raiz = buscar_raiz(descomprimir_si_zip(carpeta), clases)
    hijos = [p for p in raiz.iterdir() if p.is_dir()]
    por_clase = sum(1 for p in hijos if p.name.upper() in clases) >= max(1, len(hijos) // 2)
    items = []
    if por_clase:
        for d in sorted(hijos):
            if d.name.upper() in clases:
                items += [(f, d.name.upper(), "publico", raiz.name) for f in sorted(d.iterdir()) if f.suffix.lower() in EXTS]
    else:
        for pdir in sorted(hijos):
            for d in sorted(p for p in pdir.iterdir() if p.is_dir()):
                if d.name.upper() in clases:
                    items += [(f, d.name.upper(), pdir.name, "propio") for f in sorted(d.iterdir()) if f.suffix.lower() in EXTS]
    return items, ("clase" if por_clase else "persona"), raiz


def orden_natural(texto):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", texto)]


def bloques(items, fr_tr, fr_va):
    """parte cada (letra, persona) en bloques contiguos: primeras fotos train, luego val, al final test"""
    por = {}
    for it in sorted(items, key=lambda x: orden_natural(str(x[0]))):   # A2 antes que A10
        por.setdefault((it[1], it[2]), []).append(it)
    tr, va, te = [], [], []
    for lst in por.values():
        n = len(lst)
        tr += lst[:int(fr_tr * n)]; va += lst[int(fr_tr * n):int((fr_tr + fr_va) * n)]; te += lst[int((fr_tr + fr_va) * n):]
    return tr, va, te


def particionar(items, semilla, test_persona=None):
    rng = random.Random(semilla)
    personas = sorted({p for _, _, p, o in items if o == "propio"})
    if test_persona:                                   # prueba honesta con pocas personas: una sesion apartada
        te = [x for x in items if x[2] == test_persona]
        resto = [x for x in items if x[2] != test_persona]
        tr, va, _ = bloques(resto, 0.85, 0.15)
        info = {"tipo": f"sesion apartada: test = {test_persona} (el modelo nunca la vio)", "test": [test_persona],
                "entrenamiento": sorted({x[2] for x in resto})}
        return tr, va, te, info
    if len(personas) >= 3:
        rng.shuffle(personas)
        n_te = max(1, round(len(personas) * 0.2))
        n_va = max(1, round(len(personas) * 0.15))
        p_te, p_va = set(personas[:n_te]), set(personas[n_te:n_te + n_va])
        tr = [x for x in items if x[2] not in p_te | p_va]          # incluye el dataset publico
        va = [x for x in items if x[2] in p_va]
        te = [x for x in items if x[2] in p_te]
        info = {"tipo": "por persona", "test": sorted(p_te), "validacion": sorted(p_va),
                "entrenamiento": sorted(set(personas) - p_te - p_va) + (["publico"] if any(o != "propio" for *_, o in items) else [])}
    else:
        tr, va, te = bloques(items, 0.70, 0.15)
        info = {"tipo": "bloques contiguos por letra (optimista: fotos parecidas de la misma sesion)"}
    return tr, va, te, info


def matrices(items, clases, reduccion):
    x = np.stack([cargar(r, reduccion) for r, *_ in items]).astype(np.float32)[..., None] / 255.0
    y = np.array([clases.index(c) for _, c, *_ in items], dtype=np.int32)
    return x, y


# ---------------------------------------------------------------------------
#  Modelo
# ---------------------------------------------------------------------------
def cnn_pequena(n, lote=None):
    """CNN pequena: 4 bloques Conv(stride 2) + BN + ReLU (96 -> 48 -> 24 -> 12 -> 6), promedio global
    y la capa de salida como CONVOLUCION 1x1 (matematicamente igual a una capa densa).
    Por que 1x1 y no Dense: en la ESP32, la libreria Chirale usa kernels CMSIS-NN y su FULLY_CONNECTED
    da resultados distintos a los del PC (hasta 25 unidades INT8: era la diferencia del autotest);
    la convolucion 1x1 da EXACTAMENTE lo mismo en la placa y en el PC (comprobado)."""
    L = tf.keras.layers
    inp = L.Input((LADO, LADO, 1), batch_size=lote)
    h = inp
    for f in (16, 32, 64, 64):
        h = L.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(h)
        h = L.BatchNormalization(momentum=0.9)(h)
        h = L.ReLU()(h)
    h = L.GlobalAveragePooling2D(keepdims=True)(h)      # 1 x 1 x 64
    h = L.Dropout(0.3)(h)
    h = L.Conv2D(n, 1)(h)                              # 1 x 1 x n  (= Dense)
    h = L.Reshape((n,))(h)
    return tf.keras.Model(inp, L.Softmax()(h))


ZOOM = float(os.environ.get("SIGNBRIDGE_ZOOM", "0.12"))   # experimentos: alejar mas (manos pequenas)
VOLTEO = os.environ.get("SIGNBRIDGE_VOLTEO", "0") == "1"   # probado el 25 nov: no mejoro la prueba con otra persona


def aumentador():
    L = tf.keras.layers
    # Volteo horizontal: una letra hecha con la mano izquierda es el espejo de la misma letra con la derecha
    # (el espejo de una letra estatica es la misma letra con la otra mano), asi el modelo sirve para ambas manos.
    capas = [L.RandomFlip("horizontal")] if VOLTEO else []
    return tf.keras.Sequential(capas + [L.RandomRotation(0.06),
                                L.RandomZoom(ZOOM, fill_mode="reflect"), L.RandomTranslation(0.08, 0.08, fill_mode="reflect"),
                                L.RandomBrightness(0.3, value_range=(0, 1)), L.RandomContrast(0.3)])


def a_int8(modelo, x_rep):
    """Cuantizacion INT8 completa (entrada y salida int8). Se convierte una copia con lote fijo de 1:
    asi no aparecen operaciones de forma dinamica (SHAPE, PACK...) que TFLite Micro no trae."""
    copia = cnn_pequena(modelo.output_shape[-1], lote=1)
    copia.set_weights(modelo.get_weights())
    conv = tf.lite.TFLiteConverter.from_keras_model(copia)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([x_rep[i:i + 1]] for i in range(len(x_rep)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def predecir_int8(modelo_bytes, x):
    """Clases predichas con TFLite Micro si esta instalado (igual que la ESP32); si no, kernels de referencia."""
    it = exportar_modelo.interprete_tflite(modelo_bytes)
    d_in = it.get_input_details()[0]
    lut = exportar_modelo.tabla_entrada(*d_in["quantization"])
    px = np.round(x[..., 0] * 255).astype(np.uint8)
    try:
        from tflite_micro.python.tflite_micro import runtime
        tflm = runtime.Interpreter.from_bytes(modelo_bytes)

        def correr(q):
            tflm.set_input(q.reshape(1, LADO, LADO, 1), 0)
            tflm.invoke()
            return np.array(tflm.get_output(0)).reshape(-1)
        motor = "TFLite Micro"
    except ImportError:
        def correr(q):
            return exportar_modelo.salida_tflite(it, q)
        motor = "TFLite (referencia)"
    salidas = np.stack([correr(lut[p]) for p in px])
    return salidas.argmax(axis=1), salidas, motor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", action="append", required=True, help="carpeta de datos (se puede repetir)")
    ap.add_argument("--letras", default="".join(ESTATICAS), help="letras a reconocer (por defecto las 21 estaticas)")
    ap.add_argument("--sin-nada", action="store_true", help="no usar la clase NADA aunque exista")
    ap.add_argument("--reduccion", choices=["box", "bilinear"], default="box")
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--final", action="store_true",
                    help="tras evaluar, reentrena con TODAS las imagenes (el numero de epocas de la mejor validacion) "
                         "y exporta ese modelo; la exactitud reportada sigue siendo la de la evaluacion")
    ap.add_argument("--test-persona", default="", help="aparta esta persona/sesion del dataset propio como test (p. ej. P02)")
    ap.add_argument("--nombre", default="modelo21")
    ap.add_argument("--salida", default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--sketch", default=str(Path(__file__).resolve().parent.parent / "11_signbridge"),
                    help="carpeta del firmware donde escribir model_data.h y modelo_info.h ('' = no escribir)")
    a = ap.parse_args()

    random.seed(a.semilla); np.random.seed(a.semilla); tf.random.set_seed(a.semilla)
    pedidas = [c for c in a.letras.upper().replace(",", "")]
    buscadas = set(pedidas) | (set() if a.sin_nada else {"NADA"})
    items = []
    for carpeta in a.datos:
        it, tipo, raiz = escanear(carpeta, buscadas)
        print(f"{carpeta}: {len(it)} imagenes, organizado por {tipo} (raiz {raiz})")
        items += it
    if not items:
        sys.exit("No encontre imagenes: revisa --datos.")
    clases = sorted({c for _, c, *_ in items}, key=lambda c: (c == "NADA", c))
    faltan = sorted(set(pedidas) - set(clases))
    if faltan:
        print("Aviso: faltan letras en los datos:", "".join(faltan))
    tr, va, te, info = particionar(items, a.semilla, a.test_persona.upper() or None)
    print(f"Clases ({len(clases)}): {' '.join(clases)} | train {len(tr)}, val {len(va)}, test {len(te)} | {info['tipo']}")
    if not (tr and va and te):
        sys.exit("Alguna particion quedo vacia: faltan datos o personas.")
    xtr, ytr = matrices(tr, clases, a.reduccion)
    xva, yva = matrices(va, clases, a.reduccion)
    xte, yte = matrices(te, clases, a.reduccion)

    out = Path(a.salida) / a.nombre
    out.mkdir(parents=True, exist_ok=True)
    modelo = cnn_pequena(len(clases))
    modelo.compile(optimizer=tf.keras.optimizers.Adam(a.lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    aug = aumentador()
    ds = (tf.data.Dataset.from_tensor_slices((xtr, ytr)).shuffle(len(xtr), seed=a.semilla).batch(a.lote)
          .map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0, 1), y), num_parallel_calls=tf.data.AUTOTUNE)
          .prefetch(tf.data.AUTOTUNE))
    cb = [tf.keras.callbacks.EarlyStopping(patience=int(os.environ.get("SIGNBRIDGE_PACIENCIA", "10")), restore_best_weights=True, monitor="val_accuracy"),
          tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5)]
    hist = modelo.fit(ds, validation_data=(xva, yva), epochs=a.epocas, callbacks=cb, verbose=2)

    acc_float = float((modelo.predict(xte, verbose=0).argmax(1) == yte).mean())
    rep = xtr[np.random.permutation(len(xtr))[:min(400, len(xtr))]].astype(np.float32)
    q = a_int8(modelo, rep)
    p_int8, salidas, motor = predecir_int8(q, xte)
    acc_int8 = float((p_int8 == yte).mean())

    acc_placa = None
    host = os.environ.get("SIGNBRIDGE_TFLM_HOST")
    if host and Path(host).exists():                 # mismo TFLM que la placa, compilado en el PC
        import subprocess
        import tempfile
        lut = exportar_modelo.tabla_entrada(*exportar_modelo.interprete_tflite(q).get_input_details()[0]["quantization"])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "m.tflite").write_bytes(q)
            lut[np.round(xte[..., 0] * 255).astype(np.uint8)].astype(np.int8).tofile(Path(d) / "x.bin")
            r = subprocess.run([host, str(Path(d) / "m.tflite"), str(Path(d) / "x.bin")], capture_output=True, text=True, check=True)
        pred_placa = np.array([[int(t) for t in l.split()] for l in r.stdout.strip().splitlines()]).argmax(1)
        acc_placa = float((pred_placa == yte).mean())
        p_int8, motor, acc_int8 = pred_placa, "TFLM de Chirale (igual que la placa)", acc_placa

    n = len(clases)
    cm = np.zeros((n, n), dtype=int)
    for r, p in zip(yte, p_int8):
        cm[r, p] += 1
    por_clase = {c: {"recall": float(cm[i, i] / max(1, cm[i].sum())), "precision": float(cm[i, i] / max(1, cm[:, i].sum())),
                     "n_test": int(cm[i].sum())} for i, c in enumerate(clases)}
    metricas = {"clases": clases, "particion": info, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                "reduccion": a.reduccion, "test_acc_float": acc_float, "test_acc_int8": acc_int8,
                "caida_int8_puntos": 100 * (acc_float - acc_int8), "evaluado_con": motor,
                "test_acc_motor_placa": acc_placa,
                "tflite_int8_kb": len(q) / 1024, "parametros": int(modelo.count_params()),
                "epocas": len(hist.history["loss"]), "por_clase_int8": por_clase}
    (out / "metrics.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "labels.txt").write_text("\n".join(clases), encoding="utf-8")
    (out / "model_int8.tflite").write_bytes(q)
    np.savetxt(out / "confusion_int8.csv", cm, fmt="%d", delimiter=",", header=",".join(clases), comments="")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n), clases); ax.set_yticks(range(n), clases)
        ax.set_xlabel("Letra predicha"); ax.set_ylabel("Letra real")
        ax.set_title(f"Matriz de confusion INT8 (test) - exactitud {acc_int8:.1%}")
        for i in range(n):
            for j in range(n):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout(); fig.savefig(out / "confusion_int8.png", dpi=150); plt.close(fig)
        h = hist.history
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(h["loss"], label="train"); ax[0].plot(h["val_loss"], label="val"); ax[0].set_title("Perdida"); ax[0].legend()
        ax[1].plot(h["accuracy"], label="train"); ax[1].plot(h["val_accuracy"], label="val"); ax[1].set_title("Exactitud"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out / "curvas.png", dpi=130); plt.close(fig)
    except Exception as e:
        print("Sin graficas:", e)

    print(f"\nTEST  float: {acc_float:.3f} | INT8 ({motor}): {acc_int8:.3f} | modelo INT8 {len(q)/1024:.1f} KB")
    print("Resultados en", out.resolve())
    x_auto, y_auto = xte, yte
    if a.final:
        mejor = int(np.argmax(hist.history["val_accuracy"])) + 1
        epocas = max(10, mejor + 3)
        print(f"\nModelo final: reentrenando con TODAS las imagenes ({len(tr) + len(va) + len(te)}) durante {epocas} epocas...")
        (out / "model_int8_evaluacion.tflite").write_bytes(q)
        xall = np.concatenate([xtr, xva, xte]); yall = np.concatenate([ytr, yva, yte])
        tf.random.set_seed(a.semilla)
        final = cnn_pequena(len(clases))
        final.compile(optimizer=tf.keras.optimizers.Adam(a.lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        ds_all = (tf.data.Dataset.from_tensor_slices((xall, yall)).shuffle(len(xall), seed=a.semilla).batch(a.lote)
                  .map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0, 1), y), num_parallel_calls=tf.data.AUTOTUNE)
                  .prefetch(tf.data.AUTOTUNE))
        final.fit(ds_all, epochs=epocas, verbose=2,
                  callbacks=[tf.keras.callbacks.ReduceLROnPlateau(monitor="loss", patience=3, factor=0.5)])
        q = a_int8(final, xall[np.random.permutation(len(xall))[:min(400, len(xall))]].astype(np.float32))
        (out / "model_int8.tflite").write_bytes(q)
        metricas["modelo_exportado"] = f"final: reentrenado con todas las imagenes durante {epocas} epocas"
        (out / "metrics.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
        p_int8, _, _ = predecir_int8(q, xte)
        print(f"Modelo final INT8: {len(q)/1024:.1f} KB (exactitud sobre imagenes ya vistas, solo control: {(p_int8 == yte).mean():.3f})")
    if a.sketch:
        aciertos = np.where(p_int8 == y_auto)[0]
        k = int(aciertos[0]) if len(aciertos) else 0
        px = np.round(x_auto[k, ..., 0] * 255).astype(np.uint8)
        r = exportar_modelo.exportar(str(out / "model_int8.tflite"), str(out / "labels.txt"), a.reduccion, a.sketch,
                                     pixeles=px, nombre=a.nombre)
        print(f"Firmware actualizado en {Path(a.sketch).resolve()} (autotest con una {r['top']} de test)")


if __name__ == "__main__":
    main()
