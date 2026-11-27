"""Receptor HTTP de SignBridge (lo que la placa o el simulador llaman por Wi-Fi).

Endpoints (JSON):
  POST /letter    {"letter":"A","conf":0.93,"ts":1731700000.0,"device":"esp1"}   letra ya aceptada
  POST /frame     {"label":"A"|null,"conf":0.8,"ts":...}                          prediccion cruda por cuadro
  POST /backspace | /commit | /reset
  GET  /state     estado para el panel
Ejecutar:  python server.py     (escucha en 0.0.0.0:5000)
"""
import os
import sqlite3
import threading
import time

from flask import Flask, jsonify, request

from core import Dictionary, Stabilizer, WordBuilder

HERE = os.path.dirname(os.path.abspath(__file__))


def create_app(db_path=None, gap_s=3.0):
    app = Flask(__name__)
    db_path = db_path or os.path.join(HERE, "signbridge.db")
    db = sqlite3.connect(db_path, check_same_thread=False)
    db.executescript(
        """CREATE TABLE IF NOT EXISTS letters(ts REAL, letter TEXT, conf REAL, device TEXT);
           CREATE TABLE IF NOT EXISTS words(ts REAL, word TEXT, known INTEGER, n INTEGER);"""
    )
    lock = threading.Lock()
    dictionary = Dictionary.from_file(os.path.join(HERE, "words_es.txt"))
    builder = WordBuilder(gap_s=gap_s)
    stabilizers = {}
    recent = []

    def save_word(ts, word):
        if word:
            db.execute("INSERT INTO words VALUES (?,?,?,?)",
                       (ts, word, int(dictionary.known(word)), len(word)))
            db.commit()

    def accept(letter, conf, ts, device):
        closed = builder.add_letter(letter, ts)
        save_word(ts, closed)
        db.execute("INSERT INTO letters VALUES (?,?,?,?)", (ts, letter.upper(), conf, device))
        db.commit()
        recent.append({"ts": ts, "letter": letter.upper(), "conf": round(conf, 2)})
        del recent[:-12]

    @app.post("/letter")
    def post_letter():
        d = request.get_json(force=True)
        letter = str(d.get("letter", "")).strip()[:1]
        if not letter.isalpha():
            return jsonify(error="letter invalida"), 400
        with lock:
            accept(letter, float(d.get("conf", 1.0)), float(d.get("ts") or time.time()),
                   d.get("device", "dev"))
        return jsonify(ok=True)

    @app.post("/frame")
    def post_frame():
        d = request.get_json(force=True)
        dev = d.get("device", "dev")
        label = d.get("label")
        ts = float(d.get("ts") or time.time())
        with lock:
            st = stabilizers.setdefault(dev, Stabilizer())
            res = st.update(label, float(d.get("conf", 1.0)))
            if res:
                accept(res[0], res[1], ts, dev)
            else:
                save_word(ts, builder.tick(ts))
        return jsonify(ok=True, accepted=res[0] if res else None)

    @app.post("/backspace")
    def backspace():
        with lock:
            builder.backspace()
        return jsonify(ok=True)

    @app.post("/commit")
    def commit():
        with lock:
            now = time.time()
            save_word(now, builder.commit(now))
        return jsonify(ok=True)

    @app.post("/reset")
    def reset():
        with lock:
            builder.letters.clear()
            builder.history.clear()
            recent.clear()
            stabilizers.clear()
            db.execute("DELETE FROM letters")
            db.execute("DELETE FROM words")
            db.commit()
        return jsonify(ok=True)

    @app.get("/state")
    def state():
        with lock:
            now = time.time()
            save_word(now, builder.tick(now))
            cur = builder.current
            words = [{"ts": t, "word": w, "known": dictionary.known(w)}
                     for t, w in builder.history[-10:]][::-1]
            return jsonify(current=cur, suggestions=dictionary.suggest(cur, 3),
                           words=words, recent_letters=recent[::-1][:8],
                           total_letters=db.execute("SELECT COUNT(*) FROM letters").fetchone()[0])

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000, threaded=True)
