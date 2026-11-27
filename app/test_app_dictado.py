import json
import zlib

from app_dictado import COMANDOS, Estado, crear_app, png_gris
from core import Dictionary


class PlacaFalsa:
    def __init__(self, estado):
        self.estado, self.enviados = estado, []

    def enviar(self, c):
        self.enviados.append(c)
        if c == "v":
            self.estado.procesar({"ev": "img", "w": 96, "h": 96, "hex": bytes(range(96)).hex() * 96})
        return True


def nuevo(tmp_path):
    e = Estado(str(tmp_path / "t.db"), str(tmp_path / "d.txt"), Dictionary(["cama", "camino", "luna"]))
    return e, PlacaFalsa(e)


def test_eventos_construyen_el_dictado(tmp_path):
    e, _ = nuevo(tmp_path)
    for l, p in (("C", "C"), ("A", "CA"), ("M", "CAM")):
        e.procesar({"ev": "letra", "l": l, "c": 0.9, "palabra": p})
    r = e.resumen()
    assert r["palabra"] == "CAM" and r["sugerencias"] == ["cama", "camino"]
    e.procesar({"ev": "letra", "l": "A", "c": 0.9, "palabra": "CAMA"})
    e.procesar({"ev": "palabra", "p": "CAMA", "total": 1})
    r = e.resumen()
    assert r["palabra"] == "" and r["dictado"] == ["CAMA"]
    assert e.db.execute("SELECT word, known FROM words").fetchall() == [("CAMA", 1)]
    assert e.db.execute("SELECT COUNT(*) FROM letters").fetchone()[0] == 4
    assert "CAMA" in (tmp_path / "d.txt").read_text(encoding="utf-8")


def test_borrar_estado_y_luz(tmp_path):
    e, _ = nuevo(tmp_path)
    e.procesar({"ev": "letra", "l": "L", "c": 0.8, "palabra": "LU"})
    e.procesar({"ev": "borrar", "palabra": "L"})
    e.procesar({"ev": "estado", "palabra": "L", "pausa": 0, "lux": 45.0, "luz": "poca", "V": 5.0, "mA": 120, "mW": 600,
                "ina": 1, "ms": 350, "fps": 2.6, "total": 0})
    r = e.resumen()
    assert r["palabra"] == "L" and r["sensores"]["luz"] == "poca" and r["sensores"]["mA"] == 120


def test_rutas_y_comandos(tmp_path):
    e, placa = nuevo(tmp_path)
    c = crear_app(e, placa).test_client()
    assert c.get("/").status_code == 200
    for accion, esperado in COMANDOS.items():
        assert c.post(f"/api/cmd/{accion}").get_json()["ok"]
        assert placa.enviados[-1] == esperado
    assert placa.enviados[0] == ""                       # Enter = linea vacia
    assert c.post("/api/cmd/borrar_todo").status_code == 400
    s = c.get("/api/estado").get_json()
    assert set(s) >= {"conectado", "palabra", "dictado", "sensores", "pred", "info"}
    png = c.get("/api/camara.png")
    assert png.status_code == 200 and png.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_png_valido():
    datos = bytes(range(256)) * 36                       # 96x96
    png = png_gris(datos, 96, 96, escala=2)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    i = png.index(b"IDAT")
    largo = int.from_bytes(png[i - 4:i], "big")
    crudo = zlib.decompress(png[i + 4:i + 4 + largo])
    assert len(crudo) == 192 * (1 + 192)


def test_lineas_de_la_placa_son_json_validos():
    # formato exacto que imprime el firmware (printf de 11_signbridge.ino)
    ejemplos = ['{"ev":"pred","l":"A","c":0.87,"ok":1,"ms":352}',
                '{"ev":"letra","l":"A","c":0.91,"palabra":"CA"}',
                '{"ev":"palabra","p":"CAMA","total":3}',
                '{"ev":"estado","palabra":"CA","pausa":0,"lux":333.3,"luz":"ok","V":5.01,"mA":120.5,"mW":604,"ina":1,"ms":352,"fps":2.61,"total":3}']
    for x in ejemplos:
        assert json.loads(x)["ev"]


def _demo(tmp_path):
    from app_dictado import PlacaDemo
    from core import Dictionary
    est = Estado(str(tmp_path / "t.db"), str(tmp_path / "t.txt"), Dictionary.from_file("words_es.txt"))
    placa = PlacaDemo(est, fps=20)
    return est, placa, crear_app(est, placa, str(tmp_path / "dataset")).test_client()


def _esperar(cond, segundos=8):
    import time
    t0 = time.time()
    while not cond() and time.time() - t0 < segundos:
        time.sleep(0.05)
    return cond()


def test_video_hd_y_paginas(tmp_path):
    est, placa, cli = _demo(tmp_path)
    assert b"SignBridge" in cli.get("/").data                       # web/index.html
    assert b"Captura del dataset" in cli.get("/captura").data        # web/captura.html
    assert cli.get("/api/frame.jpg").status_code in (200, 204)
    cli.get("/api/estado")
    placa.enviar("h")                                                # lo que manda la app cada 2 s
    assert _esperar(lambda: est.jpg_n >= 3)
    r = cli.get("/api/frame.jpg")
    assert r.status_code == 200 and r.data[:2] == b"\xff\xd8"
    j = cli.get("/api/estado").get_json()
    assert j["camara"]["n"] >= 3 and j["vivo"] is True and "d" in j["pred"] and "captura" in j
    r = cli.get("/api/video.mjpg")                                   # MJPEG: el primer trozo trae un JPEG
    trozo = next(r.response)
    assert trozo.startswith(b"--cuadro") and b"\xff\xd8" in trozo
    r.close()
    assert cli.post("/api/vivo/off").get_json()["vivo"] is False
    assert cli.get("/api/estado").get_json()["vivo"] is False


def test_evento_jpg_de_la_placa(tmp_path):
    import base64
    est, _, _ = _demo(tmp_path)
    n0 = est.jpg_n
    est.procesar({"ev": "jpg", "n": 1, "b64": base64.b64encode(b"\xff\xd8hola").decode()})
    est.procesar({"ev": "jpg", "n": 2, "b64": "esto no es base64!!"})            # se ignora
    est.procesar({"ev": "jpg", "n": 3, "b64": base64.b64encode(b"no jpeg").decode()})  # se ignora
    assert est.jpg_n == n0 + 1 and est.jpg == b"\xff\xd8hola"


def test_girar_y_espejo(tmp_path):
    est, placa, cli = _demo(tmp_path)
    assert est.info["rot"] == 90
    assert cli.post("/api/cmd/girar").get_json()["ok"]
    assert _esperar(lambda: est.info.get("rot") == 180)
    cli.post("/api/cmd/espejo")
    assert _esperar(lambda: est.info.get("espejo") == 1)


def test_captura_guarda_png_y_etiquetas(tmp_path):
    import csv, os
    est, placa, cli = _demo(tmp_path)
    r = cli.post("/api/captura/iniciar", json={"persona": "../x", "letra": "A"})
    assert r.status_code == 400                                       # nada de rutas raras
    r = cli.post("/api/captura/iniciar", json={"persona": "p07", "letra": "J"})
    assert r.status_code == 400                                       # J lleva movimiento: no se captura
    r = cli.post("/api/captura/iniciar", json={"persona": "p07", "letra": "nada", "n": 4, "pausa": 0.2, "notas": "pared"})
    assert r.get_json()["ok"], r.get_json()
    assert _esperar(lambda: not est.captura["activa"], 20)
    assert est.captura["error"] == "" and est.captura["hechas"] == 4 and est.captura["msg"] == "lista"
    carpeta = tmp_path / "dataset" / "P07" / "NADA"
    pngs = sorted(os.listdir(carpeta))
    assert len(pngs) == 4 and all(open(carpeta / f, "rb").read(8) == b"\x89PNG\r\n\x1a\n" for f in pngs)
    filas = list(csv.reader(open(tmp_path / "dataset" / "labels.csv", encoding="utf-8")))
    assert filas[0][:3] == ["archivo", "persona", "letra"] and len(filas) == 5 and filas[1][2] == "NADA"
    j = cli.get("/api/captura/resumen?persona=P07").get_json()
    assert j["cuenta"]["NADA"] == 4 and j["cuenta"]["A"] == 0 and "P07" in j["personas"]
    assert cli.get("/api/captura/ultima.png").data[:4] == b"\x89PNG"
    # una segunda ronda no pisa los archivos anteriores
    cli.post("/api/captura/iniciar", json={"persona": "P07", "letra": "NADA", "n": 2, "pausa": 0.2})
    assert _esperar(lambda: not est.captura["activa"], 20)
    assert len(os.listdir(carpeta)) == 6


def test_modo_pc_dictado_doble(tmp_path):
    est, placa, cli = _demo(tmp_path)
    est.modo_pc = True                                   # (sin modelo: se prueba solo la logica del dictado)
    est.agregar_letra("H", 0.9); est.agregar_letra("O", 0.8)
    est.procesar({"ev": "letra", "l": "K", "palabra": "K"})          # la placa dice otra cosa: va aparte
    assert est.palabra == "HO" and est.placa_palabra == "K"
    est.procesar({"ev": "borrar", "palabra": ""})                    # BOOT largo = borrar letra del PC
    assert est.palabra == "H"
    est.procesar({"ev": "palabra", "p": ""})                         # BOOT corto = registrar la palabra del PC
    assert est.dictado[-1] == "H" and est.palabra == ""
    est.agregar_letra("A", 0.9)
    assert cli.post("/api/cmd/enter").get_json()["ok"]               # Enter en la app
    est.procesar({"ev": "palabra", "p": "K"})                        # la placa responde: no se registra dos veces
    assert est.dictado[-2:] == ["H", "A"]
    j = cli.get("/api/estado").get_json()
    assert j["reconoce"] == "placa"                                  # sin reconocedor cargado, el resumen no cambia
