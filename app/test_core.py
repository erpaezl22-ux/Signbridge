import random
from core import CircularBuffer, VotingWindow, Stabilizer, WordBuilder, Dictionary


def feed(stab, seq):
    out = []
    for lab, conf in seq:
        r = stab.update(lab, conf)
        if r:
            out.append(r[0])
    return out


def sign(ch, n=12, conf=0.9):
    return [(ch, conf)] * n


def release(n=7):
    return [(None, 1.0)] * n


def test_circular_buffer():
    b = CircularBuffer(3)
    assert [b.push(x) for x in (1, 2, 3, 4, 5)] == [None, None, None, 1, 2]
    assert b.items() == [3, 4, 5] and len(b) == 3


def test_voting_counts_stay_consistent():
    vw = VotingWindow(8, 5, 0.6)
    random.seed(1)
    for _ in range(500):
        vw.update(random.choice("ABC"), random.random())
        assert sum(vw.count.values()) == len(vw.buf) <= 8


def test_word_vida_and_double_letter_needs_release():
    s = Stabilizer()
    assert feed(s, sign("V") + release() + sign("I") + release() + sign("D") + release() + sign("A")) == list("VIDA")
    s = Stabilizer()
    assert feed(s, sign("L") + sign("L")) == ["L"]                       # sin soltar: una sola L
    s = Stabilizer()
    assert feed(s, sign("L") + release() + sign("L")) == ["L", "L"]      # soltando: dos


def test_noise_does_not_create_letters():
    # un cuadro equivocado cada 5 (20 % de ruido, aislado) no debe crear letras
    wrong = "ACDIVWY"
    s = Stabilizer()
    seq = []
    for ch in "BOLA":
        for i in range(16):
            seq.append((wrong[i % len(wrong)], 0.4) if i % 5 == 2 else (ch, 0.9))
        seq += release()
    assert feed(s, seq) == list("BOLA")


def test_low_confidence_rejected():
    assert feed(Stabilizer(), sign("A", 20, 0.3)) == []


def test_word_builder_gap_and_backspace():
    wb = WordBuilder(gap_s=3.0)
    wb.add_letter("o", 0.0)
    wb.add_letter("l", 1.0)
    wb.add_letter("a", 2.0)
    assert wb.current == "OLA" and wb.tick(4.0) is None
    wb.backspace()
    assert wb.current == "OL"
    assert wb.tick(6.0) == "OL"
    wb.add_letter("v", 7.0)
    assert wb.add_letter("o", 20.0) == "V"          # la pausa cierra la anterior
    assert [w for _, w in wb.history] == ["OL", "V"]


def test_dictionary():
    d = Dictionary(["vida", "viola", "vaca"])
    assert d.suggest("vi") == ["vida", "viola"] and d.known("VACA") and not d.known("xx")
    assert d.suggest("") == [] and d.suggest("z") == []
