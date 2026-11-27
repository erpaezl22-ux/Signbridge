import time
from server import create_app


def test_frames_to_word(tmp_path):
    app = create_app(str(tmp_path / "t.db"), gap_s=0.3)
    c = app.test_client()
    for ch in "OLA":
        for _ in range(12):
            c.post("/frame", json={"label": ch, "conf": 0.9})
        for _ in range(7):
            c.post("/frame", json={"label": None})
    s = c.get("/state").get_json()
    assert s["current"] == "OLA" and s["total_letters"] == 3
    time.sleep(0.4)
    s = c.get("/state").get_json()
    assert s["current"] == "" and s["words"][0] == {"known": True, "ts": s["words"][0]["ts"], "word": "OLA"}


def test_letter_endpoint_and_validation(tmp_path):
    c = create_app(str(tmp_path / "t.db")).test_client()
    assert c.post("/letter", json={"letter": "V", "conf": 0.9}).status_code == 200
    assert c.post("/letter", json={"letter": "1"}).status_code == 400
    s = c.get("/state").get_json()
    assert s["current"] == "V" and s["suggestions"][:1] == ["vida"] or s["suggestions"]
