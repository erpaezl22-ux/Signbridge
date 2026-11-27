// Lee una imagen gris cruda, aplica preproceso.h y escribe 96x96. Uso: test_pre w h bilineal in out
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../../11_signbridge/preproceso.h"
int main(int argc, char** argv) {
  int w = atoi(argv[1]), h = atoi(argv[2]), bil = atoi(argv[3]);
  std::vector<uint8_t> img(w * h); FILE* f = fopen(argv[4], "rb"); fread(img.data(), 1, img.size(), f); fclose(f);
  int lado = w < h ? w : h;
  pre::Coefs c; if (!pre::calcular(c, lado, 96, bil)) return 2;
  std::vector<uint8_t> tmp(lado * 96), out(96 * 96);
  pre::recortarYReducir(img.data(), w, h, c, tmp.data(), out.data());
  f = fopen(argv[5], "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f);
  return 0;
}
