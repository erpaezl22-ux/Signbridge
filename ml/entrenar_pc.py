#!/usr/bin/env python3
"""
SignBridge - modelo para el PC (mas grande y preciso que el de la placa).

MobileNetV2 preentrenado en ImageNet (pesos de github.com/JonathanCMitchell/mobilenet_v2_keras),
afinado con las fotos 96x96 en gris (Kaggle + dataset propio). Se exporta a ONNX para correrlo en
la app del PC con onnxruntime (funciona en Python 3.14).

  Prueba honesta (deja una persona fuera, el modelo nunca la ve):
    python entrenar_pc.py --test-persona P03 --nombre pc_testP03
  Modelo final (todas las fotos) + exportar a ONNX:
    python entrenar_pc.py --final --nombre pc_v1 --onnx ../signbridge_app/signbridge/modelo/
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import entrenar as E  # noqa: E402

CLASES = list(E.ESTATICAS) + ["NADA"]


def cargar_todo(datos, cache):
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["x"], z["y"], list(z["persona"]), list(z["origen"]), list(z["ruta"])
    items = []
    for d in datos:
        it, modo, raiz = E.escanear(d, set(CLASES))
        print(f"{d}: {len(it)} imagenes ({modo})")
        items += it
    items.sort(key=lambda t: E.orden_natural(str(t[0])))
    x = np.stack([E.cargar(r, "box") for r, *_ in items]).astype(np.uint8)
    y = np.array([CLASES.index(c) for _, c, *_ in items], np.int32)
    per = [p for _, _, p, _ in items]
    ori = [o for *_, o in items]
    rutas = [str(r) for r, *_ in items]
    if cache:
        np.savez_compressed(cache, x=x, y=y, persona=np.array(per), origen=np.array(ori), ruta=np.array(rutas))
    return x, y, per, ori, rutas


def bloques_idx(grupos, fr_tr, fr_va):
    """indices por (clase, persona) en orden: primeras fotos train, luego val, el resto test"""
    tr, va, te = [], [], []
    for idx in grupos.values():
        n = len(idx)
        tr += idx[:int(fr_tr * n)]; va += idx[int(fr_tr * n):int((fr_tr + fr_va) * n)]; te += idx[int((fr_tr + fr_va) * n):]
    return np.array(tr), np.array(va), np.array(te)


def particion(y, per, test_persona):
    grupos = {}
    for i, (c, p) in enumerate(zip(y, per)):
        if p != test_persona:
            grupos.setdefault((c, p), []).append(i)
    if test_persona:
        tr, va, _ = bloques_idx(grupos, 0.85, 0.15)
        te = np.array([i for i, p in enumerate(per) if p == test_persona])
        return tr, va, te
    return bloques_idx(grupos, 0.70, 0.15)


def crear_modelo(alpha, pesos):
    L = tf.keras.layers
    inp = tf.keras.Input((96, 96, 1), name="imagen")                  # gris 0..255 (float)
    h = L.Concatenate()([inp, inp, inp])
    h = L.Rescaling(1 / 127.5, offset=-1)(h)                          # como espera MobileNetV2
    base = tf.keras.applications.MobileNetV2(input_shape=(96, 96, 3), alpha=alpha, include_top=False, weights=pesos)
    h = base(h)
    h = L.GlobalAveragePooling2D()(h)
    h = L.Dropout(0.3)(h)
    out = L.Dense(len(CLASES), activation="softmax", name="probs")(h)
    return tf.keras.Model(inp, out), base


def aumentador(volteo):
    L = tf.keras.layers
    capas = [L.RandomFlip("horizontal")] if volteo else []
    return tf.keras.Sequential(capas + [
        L.RandomRotation(0.08, fill_mode="reflect"), L.RandomZoom((-0.2, 0.3), fill_mode="reflect"),
        L.RandomTranslation(0.12, 0.12, fill_mode="reflect"),
        L.RandomBrightness(0.35, value_range=(0, 255)), L.RandomContrast(0.35)])


def lotes(x, y, w, aug, lote, mezclar):
    ds = tf.data.Dataset.from_tensor_slices((x.astype(np.float32)[..., None], y, w))
    if mezclar:
        ds = ds.shuffle(len(x), reshuffle_each_iteration=True)
    ds = ds.batch(lote)
    if aug is not None:
        ds = ds.map(lambda a, b, c: (tf.clip_by_value(aug(a, training=True), 0, 255), b, c), num_parallel_calls=2)
    return ds.prefetch(2)


def entrenar(x, y, w, xv, yv, a, ep1, ep2):
    modelo, base = crear_modelo(a.alpha, a.pesos)
    aug = aumentador(a.volteo)
    dtr = lotes(x, y, w, aug, a.lote, True)
    dva = lotes(xv, yv, np.ones(len(yv), np.float32), None, 128, False) if xv is not None else None
    hist = {}
    base.trainable = False
    modelo.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = modelo.fit(dtr, validation_data=dva, epochs=ep1, verbose=2)
    base.trainable = True
    pasos = ep2 * int(np.ceil(len(x) / a.lote))
    lr = tf.keras.optimizers.schedules.CosineDecay(a.lr, pasos, alpha=0.05)
    modelo.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = []
    if dva is not None:
        cb = [tf.keras.callbacks.ModelCheckpoint("/tmp/mejor_pc.weights.h5", monitor="val_accuracy", save_best_only=True,
                                                 save_weights_only=True)]
    h2 = modelo.fit(dtr, validation_data=dva, epochs=ep2, verbose=2, callbacks=cb)
    for k in h1.history:
        hist[k] = h1.history[k] + h2.history.get(k, [])
    mejor = None
    if dva is not None:
        modelo.load_weights("/tmp/mejor_pc.weights.h5")
        mejor = int(np.argmax(h2.history["val_accuracy"])) + 1
    return modelo, hist, mejor


def evaluar(modelo, x, y, per):
    p = modelo.predict(x.astype(np.float32)[..., None], batch_size=128, verbose=0)
    pred = p.argmax(1)
    res = {"acierto": float((pred == y).mean()), "n": int(len(y))}
    for g in sorted(set(per)):
        m = np.array([q == g for q in per])
        res[f"acierto_{g}"] = float((pred[m] == y[m]).mean())
    nada = CLASES.index("NADA")
    res["nada_bien"] = int(((y == nada) & (pred == nada)).sum()); res["nada_total"] = int((y == nada).sum())
    res["letra_como_nada"] = int(((y != nada) & (pred == nada)).sum())
    res["nada_como_letra"] = int(((y == nada) & (pred != nada)).sum())
    res["por_clase"] = {c: float((pred[y == i] == i).mean()) if (y == i).any() else None for i, c in enumerate(CLASES)}
    cm = np.zeros((len(CLASES), len(CLASES)), int)
    for t, q in zip(y, pred):
        cm[t, q] += 1
    return res, cm


def exportar_onnx(modelo, carpeta, nombre, info):
    import tf2onnx
    os.makedirs(carpeta, exist_ok=True)
    spec = (tf.TensorSpec((None, 96, 96, 1), tf.float32, name="imagen"),)
    destino = os.path.join(carpeta, "signbridge_pc.onnx")
    tf2onnx.convert.from_keras(modelo, input_signature=spec, opset=13, output_path=destino)
    with open(os.path.join(carpeta, "signbridge_pc.json"), "w", encoding="utf-8") as f:
        json.dump({"nombre": nombre, "clases": CLASES, "entrada": "gris 96x96, valores 0..255 (float32), forma (N,96,96,1)",
                   "preproceso": "cuadrado central -> 96x96 con Pillow BOX (igual que la placa)", **info}, f, ensure_ascii=False, indent=2)
    return destino


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", action="append", default=[])
    ap.add_argument("--cache", default="/home/claude/cache_pc.npz")
    ap.add_argument("--test-persona", default="")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--nombre", default="pc_v1")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--pesos", default="/home/claude/pesos/mnv2_96_notop.h5")
    ap.add_argument("--ep1", type=int, default=3)
    ap.add_argument("--ep2", type=int, default=14)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--peso-propio", type=float, default=2.0, help="cuanto pesa cada foto propia frente a una de Kaggle")
    ap.add_argument("--volteo", action="store_true")
    ap.add_argument("--onnx", default="")
    a = ap.parse_args()
    t0 = time.time()
    tf.keras.utils.set_random_seed(42)
    x, y, per, ori, _ = cargar_todo(a.datos, a.cache)
    w = np.array([a.peso_propio if o == "propio" else 1.0 for o in ori], np.float32)
    salida = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.nombre)
    os.makedirs(salida, exist_ok=True)
    tr, va, te = particion(y, per, a.test_persona.upper() or None)
    print(f"train {len(tr)} | val {len(va)} | test {len(te)} | test = {a.test_persona or 'bloques (optimista)'}", flush=True)
    modelo, hist, mejor = entrenar(x[tr], y[tr], w[tr], x[va], y[va], a, a.ep1, a.ep2)
    res, cm = evaluar(modelo, x[te], y[te], [per[i] for i in te])
    print("TEST", json.dumps({k: v for k, v in res.items() if k != "por_clase"}), flush=True)
    metricas = {"nombre": a.nombre, "test": a.test_persona or "bloques contiguos (optimista)", "mejor_epoca_fase2": mejor,
                "alpha": a.alpha, "volteo": a.volteo, "peso_propio": a.peso_propio, **res,
                "historial": {k: [float(v) for v in vs] for k, vs in hist.items()}}
    np.savetxt(os.path.join(salida, "confusion.csv"), cm, fmt="%d", delimiter=",", header=",".join(CLASES))
    if a.final:
        ep2 = max(4, mejor or a.ep2)
        print(f"Modelo final: todas las fotos ({len(x)}), {a.ep1}+{ep2} epocas", flush=True)
        tf.keras.utils.set_random_seed(42)
        modelo, _, _ = entrenar(x, y, w, None, None, a, a.ep1, ep2)
        modelo.save(os.path.join(salida, "modelo_pc.keras"))
        if a.onnx:
            destino = exportar_onnx(modelo, a.onnx, a.nombre, {"evaluacion": {k: v for k, v in res.items() if k != "por_clase"}})
            import onnxruntime as ort
            s = ort.InferenceSession(destino, providers=["CPUExecutionProvider"])
            muestra = x[:64].astype(np.float32)[..., None]
            d = np.abs(s.run(None, {s.get_inputs()[0].name: muestra})[0] - modelo.predict(muestra, verbose=0)).max()
            print(f"ONNX en {destino} | diferencia maxima con Keras: {d:.2e}", flush=True)
            metricas["onnx_dif_max"] = float(d)
    metricas["minutos"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(salida, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)
    print("FIN", metricas["minutos"], "min", flush=True)


if __name__ == "__main__":
    main()
