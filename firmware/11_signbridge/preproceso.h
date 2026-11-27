// ============================================================================
//  Preprocesado IDENTICO al del entrenamiento (Pillow):
//    recorte del cuadrado central -> reduccion a 96x96 (filtro BOX o BILINEAR)
//  Es una copia de Resample.c de Pillow (precompute_coeffs + normalize_coeffs_8bpc
//  + pasadas horizontal y vertical en enteros), asi la red ve EXACTAMENTE los mismos
//  pixeles que vio en el entrenamiento. Comprobado byte a byte contra Pillow 12.
// ============================================================================
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

namespace pre {

static const int PREC = 32 - 8 - 2;   // PRECISION_BITS de Pillow

struct Coefs {
  int entrada = 0, salida = 0, ksize = 0;
  int16_t* xmin = nullptr;
  int16_t* xmax = nullptr;
  int32_t* k = nullptr;              // salida * ksize coeficientes en punto fijo
};

static inline double filtroBox(double x) { return (x > -0.5 && x <= 0.5) ? 1.0 : 0.0; }
static inline double filtroBilineal(double x) {
  if (x < 0.0) x = -x;
  return x < 1.0 ? 1.0 - x : 0.0;
}

static void liberar(Coefs& c) {
  free(c.xmin); free(c.xmax); free(c.k);
  c.xmin = c.xmax = nullptr; c.k = nullptr; c.entrada = c.salida = c.ksize = 0;
}

// Coeficientes para pasar de 'entrada' a 'salida' pixeles en un eje.
static bool calcular(Coefs& c, int entrada, int salida, bool bilineal) {
  liberar(c);
  double escala = (double)entrada / salida;
  double fescala = escala < 1.0 ? 1.0 : escala;
  double soporte = (bilineal ? 1.0 : 0.5) * fescala;
  int ksize = (int)ceil(soporte) * 2 + 1;
  c.xmin = (int16_t*)malloc(salida * sizeof(int16_t));
  c.xmax = (int16_t*)malloc(salida * sizeof(int16_t));
  c.k = (int32_t*)malloc((size_t)salida * ksize * sizeof(int32_t));
  double* w = (double*)malloc(ksize * sizeof(double));
  if (!c.xmin || !c.xmax || !c.k || !w) { free(w); liberar(c); return false; }
  for (int xx = 0; xx < salida; xx++) {
    double centro = (xx + 0.5) * escala;
    double ss = 1.0 / fescala, ww = 0.0;
    int xmin = (int)(centro - soporte + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = (int)(centro + soporte + 0.5);
    if (xmax > entrada) xmax = entrada;
    xmax -= xmin;
    for (int x = 0; x < xmax; x++) {
      double t = (x + xmin - centro + 0.5) * ss;
      w[x] = bilineal ? filtroBilineal(t) : filtroBox(t);
      ww += w[x];
    }
    for (int x = 0; x < ksize; x++) {
      double v = 0.0;
      if (x < xmax) v = (ww != 0.0) ? w[x] / ww : w[x];
      c.k[xx * ksize + x] = v < 0 ? (int32_t)(-0.5 + v * (1 << PREC)) : (int32_t)(0.5 + v * (1 << PREC));
    }
    c.xmin[xx] = (int16_t)xmin;
    c.xmax[xx] = (int16_t)xmax;
  }
  free(w);
  c.entrada = entrada; c.salida = salida; c.ksize = ksize;
  return true;
}

static inline uint8_t clip8(int32_t v) {
  if (v >= (1 << PREC << 8)) return 255;
  if (v <= 0) return 0;
  return (uint8_t)(v >> PREC);
}

// img: imagen gris de w x h (1 byte por pixel). Toma el cuadrado central de lado min(w,h)
// y lo reduce a c.salida x c.salida. tmp: buffer de lado * c.salida bytes.
// Los coeficientes 'c' deben haberse calculado con entrada = min(w,h).
static void recortarYReducir(const uint8_t* img, int w, int h, const Coefs& c, uint8_t* tmp, uint8_t* salida) {
  const int lado = c.entrada, n = c.salida, ks = c.ksize;
  const int x0 = (w - lado) / 2, y0 = (h - lado) / 2;
  // 1) pasada horizontal: lado filas x n columnas
  for (int y = 0; y < lado; y++) {
    const uint8_t* fila = img + (size_t)(y0 + y) * w + x0;
    for (int xx = 0; xx < n; xx++) {
      const int32_t* k = &c.k[xx * ks];
      const int xmin = c.xmin[xx], xmax = c.xmax[xx];
      int32_t s = 1 << (PREC - 1);
      for (int x = 0; x < xmax; x++) s += (int32_t)fila[x + xmin] * k[x];
      tmp[y * n + xx] = clip8(s);
    }
  }
  // 2) pasada vertical: n x n
  for (int yy = 0; yy < n; yy++) {
    const int32_t* k = &c.k[yy * ks];
    const int ymin = c.xmin[yy], ymax = c.xmax[yy];
    for (int xx = 0; xx < n; xx++) {
      int32_t s = 1 << (PREC - 1);
      for (int y = 0; y < ymax; y++) s += (int32_t)tmp[(y + ymin) * n + xx] * k[y];
      salida[yy * n + xx] = clip8(s);
    }
  }
}

}  // namespace pre
