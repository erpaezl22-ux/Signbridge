// ============================================================================
//  Ventana de votacion + estabilizador + palabra en construccion + dictado.
//  Es la misma logica de signbridge_app/core.py (CircularBuffer, VotingWindow,
//  Stabilizer, WordBuilder), llevada a C++ sin memoria dinamica.
// ============================================================================
#pragma once
#include <stdint.h>
#include <string.h>

static const int VOT_MAX_CLASES = 64;
static const int VOT_MAX_VENTANA = 32;

// etiqueta = 0..n-1 (letra) o -1 (sin sena clara / sin mano)
class Votacion {
 public:
  void configurar(int nClases, int ventana, int votosMin, float confMin) {
    n_ = nClases < VOT_MAX_CLASES ? nClases : VOT_MAX_CLASES;
    k_ = ventana < VOT_MAX_VENTANA ? ventana : VOT_MAX_VENTANA;
    if (k_ < 1) k_ = 1;
    votosMin_ = votosMin;
    confMin_ = confMin;
    reiniciar();
  }
  void reiniciar() {
    cabeza_ = tam_ = 0;
    for (int i = 0; i <= VOT_MAX_CLASES; i++) { cuenta_[i] = 0; suma_[i] = 0.0f; }
    armado_ = true;
    ultima_ = -2;
  }
  // Agrega un cuadro. Devuelve la letra aceptada (>= 0) o -1 si no se acepta nada.
  int actualizar(int etiqueta, float conf) {
    int slot = (etiqueta < 0 || etiqueta >= n_) ? n_ : etiqueta;   // n_ = "sin sena"
    if (tam_ == k_) {                                                   // sale el mas viejo: O(1)
      int viejo = bufSlot_[cabeza_];
      cuenta_[viejo]--;
      suma_[viejo] -= bufConf_[cabeza_];
    } else {
      tam_++;
    }
    bufSlot_[cabeza_] = (int8_t)slot;
    bufConf_[cabeza_] = conf;
    cabeza_ = (cabeza_ + 1) % k_;
    cuenta_[slot]++;
    suma_[slot] += conf;

    int may = mayoria();                    // -2 = nada fiable; n_ = sin sena; 0..n-1 letra
    if (may == -2) return -1;
    if (may == n_) { armado_ = true; return -1; }
    if (armado_ || may != ultima_) {        // una letra se acepta UNA vez por sena
      armado_ = false;
      ultima_ = may;
      return may;
    }
    return -1;
  }
  // Votos que lleva la clase mas votada (para mostrar progreso en la pantalla)
  int votosLider(int* clase) const {
    int mejor = n_, v = -1;
    for (int i = 0; i < n_; i++) if (cuenta_[i] > v) { v = cuenta_[i]; mejor = i; }
    if (clase) *clase = mejor;
    return v < 0 ? 0 : v;
  }
  float confMedia(int clase) const {
    if (clase < 0 || clase > n_ || cuenta_[clase] == 0) return 0.0f;
    return suma_[clase] / cuenta_[clase];
  }

 private:
  int mayoria() const {                     // O(C)
    int mejor = -1, votos = 0;
    for (int i = 0; i <= n_; i++) if (cuenta_[i] > votos) { votos = cuenta_[i]; mejor = i; }
    if (mejor < 0 || votos < votosMin_) return -2;
    if (mejor != n_ && suma_[mejor] / votos < confMin_) return -2;
    return mejor;
  }
  int n_ = 0, k_ = 8, votosMin_ = 5;
  float confMin_ = 0.6f;
  int8_t bufSlot_[VOT_MAX_VENTANA];
  float bufConf_[VOT_MAX_VENTANA];
  int cabeza_ = 0, tam_ = 0;
  int cuenta_[VOT_MAX_CLASES + 1];
  float suma_[VOT_MAX_CLASES + 1];
  bool armado_ = true;
  int ultima_ = -2;
};

// Palabra en construccion + historial del dictado (ultimas palabras registradas)
template <int MAXLEN, int HIST>
class Dictado {
 public:
  Dictado() { limpiarTodo(); }
  void limpiarTodo() { palabra_[0] = 0; nHist_ = 0; total_ = 0; for (int i = 0; i < HIST; i++) hist_[i][0] = 0; }
  // Agrega una letra (o etiqueta de varias letras). false si la palabra ya esta llena.
  bool agregar(const char* letra) {
    size_t a = strlen(palabra_), b = strlen(letra);
    if (a + b > (size_t)MAXLEN) return false;
    memcpy(palabra_ + a, letra, b + 1);
    return true;
  }
  bool borrarLetra() {
    size_t a = strlen(palabra_);
    if (!a) return false;
    palabra_[a - 1] = 0;
    return true;
  }
  void borrarPalabra() { palabra_[0] = 0; }
  // Enter: pasa la palabra al dictado. Devuelve false si estaba vacia.
  bool registrar() {
    if (!palabra_[0]) return false;
    for (int i = HIST - 1; i > 0; i--) memcpy(hist_[i], hist_[i - 1], MAXLEN + 1);
    memcpy(hist_[0], palabra_, MAXLEN + 1);
    if (nHist_ < HIST) nHist_++;
    total_++;
    palabra_[0] = 0;
    return true;
  }
  const char* palabra() const { return palabra_; }
  const char* reciente(int i) const { return i < nHist_ ? hist_[i] : ""; }   // 0 = la ultima
  int nRecientes() const { return nHist_; }
  int total() const { return total_; }

 private:
  char palabra_[MAXLEN + 1];
  char hist_[HIST][MAXLEN + 1];
  int nHist_ = 0, total_ = 0;
};
