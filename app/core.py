"""Nucleo de SignBridge: de predicciones por cuadro a letras y palabras.

Estructuras de datos (las mismas que se llevaran a la ESP32):
  - CircularBuffer: ultimas K predicciones. Insertar O(1), espacio O(K).
  - VotingWindow:   contadores por clase sobre el buffer. Actualizar O(1),
                    mayoria O(C) con C clases.
  - Dictionary:     tabla hash palabra -> datos y prefijo -> sugerencias,
                    busqueda O(1) promedio.
"""


class CircularBuffer:
    def __init__(self, k):
        if k <= 0:
            raise ValueError("k debe ser > 0")
        self.k = k
        self.buf = [None] * k
        self.head = 0      # proxima posicion de escritura (= la mas vieja si esta lleno)
        self.size = 0

    def push(self, x):
        """Inserta x en O(1). Devuelve el elemento que sale (o None)."""
        evicted = None
        if self.size == self.k:
            evicted = self.buf[self.head]
        else:
            self.size += 1
        self.buf[self.head] = x
        self.head = (self.head + 1) % self.k
        return evicted

    def items(self):
        """Del mas viejo al mas nuevo."""
        if self.size < self.k:
            return self.buf[:self.size]
        return self.buf[self.head:] + self.buf[:self.head]

    def __len__(self):
        return self.size


class VotingWindow:
    """Ventana de votacion. label=None significa 'no hay mano'."""

    def __init__(self, size=8, min_votes=5, min_conf=0.6):
        self.buf = CircularBuffer(size)
        self.min_votes = min_votes
        self.min_conf = min_conf
        self.count = {}
        self.conf_sum = {}

    def update(self, label, conf=1.0):
        evicted = self.buf.push((label, conf))                 # O(1)
        self.count[label] = self.count.get(label, 0) + 1
        self.conf_sum[label] = self.conf_sum.get(label, 0.0) + conf
        if evicted is not None:
            old, c = evicted
            self.count[old] -= 1
            self.conf_sum[old] -= c
            if self.count[old] == 0:
                del self.count[old]
                del self.conf_sum[old]
        return self.majority()

    def majority(self):
        """(label, confianza media, votos) si hay una mayoria fiable; si no, None. O(C)."""
        if not self.count:
            return None
        label = max(self.count, key=self.count.get)
        votes = self.count[label]
        mean = self.conf_sum[label] / votes
        if votes < self.min_votes:
            return None
        if label is not None and mean < self.min_conf:
            return None
        return label, mean, votes


class Stabilizer:
    """Acepta cada letra UNA vez por sena.

    Una letra repetida (por ejemplo LL) exige bajar la mano entre una y otra:
    la ventana debe ver 'sin mano' antes de aceptar la misma letra otra vez.
    """

    def __init__(self, window=8, min_votes=5, min_conf=0.6):
        self.vw = VotingWindow(window, min_votes, min_conf)
        self.armed = True
        self.last = None

    def update(self, label, conf=1.0):
        res = self.vw.update(label, conf)
        if res is None:
            return None
        lab, mean, _ = res
        if lab is None:
            self.armed = True
            return None
        if self.armed or lab != self.last:
            self.armed = False
            self.last = lab
            return lab, mean
        return None


class WordBuilder:
    """Junta letras aceptadas en palabras. Una pausa de gap_s segundos cierra la palabra."""

    def __init__(self, gap_s=3.0, max_len=20):
        self.gap_s = gap_s
        self.max_len = max_len
        self.letters = []
        self.last_ts = None
        self.history = []          # (ts, palabra)

    @property
    def current(self):
        return "".join(self.letters)

    def tick(self, now):
        """Cierra la palabra si paso la pausa. Devuelve la palabra cerrada o None."""
        if self.letters and self.last_ts is not None and now - self.last_ts >= self.gap_s:
            return self.commit(self.last_ts)
        return None

    def add_letter(self, letter, ts):
        closed = self.tick(ts)
        self.letters.append(letter.upper())
        self.last_ts = ts
        if len(self.letters) >= self.max_len:
            closed = self.commit(ts) or closed
        return closed

    def backspace(self):
        if self.letters:
            self.letters.pop()

    def commit(self, ts=None):
        word = self.current
        if not word:
            return None
        self.history.append((ts if ts is not None else self.last_ts, word))
        self.letters = []
        return word


class Dictionary:
    """Tabla hash: palabra -> datos y prefijo -> sugerencias (O(1) promedio)."""

    def __init__(self, words):
        self.entries = {}
        self.prefix = {}
        for rank, w in enumerate(words):
            w = w.strip().lower()
            if not w or w in self.entries:
                continue
            self.entries[w] = {"rank": rank}
            for i in range(1, len(w) + 1):
                self.prefix.setdefault(w[:i], []).append(w)

    @classmethod
    def from_file(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls([ln for ln in fh if ln.strip() and not ln.startswith("#")])

    def known(self, word):
        return word.lower() in self.entries

    def suggest(self, prefix, n=3):
        if not prefix:
            return []
        return self.prefix.get(prefix.lower(), [])[:n]
