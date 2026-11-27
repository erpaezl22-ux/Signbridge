// Pruebas en el PC de la logica embebida (palabra.h): mismos casos que test_core.py
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "../../11_signbridge/palabra.h"

static int fallos = 0;
#define CHECK(c) do { if (!(c)) { printf("FALLA linea %d: %s\n", __LINE__, #c); fallos++; } } while (0)
static const char* AB = "ABCDILOVWY";   // indices de prueba
static int idx(char ch) { return (int)(strchr(AB, ch) - AB); }

struct Paso { int lab; float conf; };
static std::vector<Paso> sena(char ch, int n = 12, float c = 0.9f) { return std::vector<Paso>(n, {idx(ch), c}); }
static std::vector<Paso> soltar(int n = 7) { return std::vector<Paso>(n, {-1, 1.0f}); }
static std::vector<Paso> operator+(std::vector<Paso> a, const std::vector<Paso>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
static std::string alimentar(Votacion& v, const std::vector<Paso>& s) {
  std::string out;
  for (auto& p : s) { int r = v.actualizar(p.lab, p.conf); if (r >= 0) out += AB[r]; }
  return out;
}
static Votacion nueva() { Votacion v; v.configurar(10, 8, 5, 0.6f); return v; }

int main() {
  { Votacion v = nueva(); CHECK(alimentar(v, sena('V') + soltar() + sena('I') + soltar() + sena('D') + soltar() + sena('A')) == "VIDA"); }
  { Votacion v = nueva(); CHECK(alimentar(v, sena('L') + sena('L')) == "L"); }
  { Votacion v = nueva(); CHECK(alimentar(v, sena('L') + soltar() + sena('L')) == "LL"); }
  { // ruido aislado del 20 % no crea letras
    const char* mal = "ACDIVWY"; Votacion v = nueva(); std::vector<Paso> s;
    for (char ch : std::string("BOLA")) {
      for (int i = 0; i < 16; i++) s.push_back(i % 5 == 2 ? Paso{idx(mal[i % 7]), 0.4f} : Paso{idx(ch), 0.9f});
      s = s + soltar();
    }
    CHECK(alimentar(v, s) == "BOLA");
  }
  { Votacion v = nueva(); CHECK(alimentar(v, sena('A', 20, 0.3f)) == ""); }
  { // las cuentas nunca se descuadran
    Votacion v = nueva(); srand(1);
    for (int i = 0; i < 2000; i++) { v.actualizar(rand() % 11 - 1, (rand() % 100) / 100.0f); }
    int c; int vl = v.votosLider(&c); CHECK(vl >= 0 && vl <= 8);
  }
  { // dictado
    Dictado<16, 4> d;
    CHECK(!d.registrar());
    d.agregar("H"); d.agregar("O"); d.agregar("L"); d.agregar("A");
    CHECK(std::string(d.palabra()) == "HOLA");
    d.borrarLetra(); CHECK(std::string(d.palabra()) == "HOL");
    d.agregar("A"); CHECK(d.registrar()); CHECK(std::string(d.palabra()) == "");
    d.agregar("C"); d.agregar("A"); d.registrar();
    CHECK(std::string(d.reciente(0)) == "CA" && std::string(d.reciente(1)) == "HOLA" && d.total() == 2);
    for (int i = 0; i < 20; i++) d.agregar("X");
    CHECK(std::string(d.palabra()).size() == 16);
    for (int i = 0; i < 6; i++) { d.borrarPalabra(); d.agregar("Q"); d.registrar(); }
    CHECK(d.nRecientes() == 4 && d.total() == 8);
  }
  printf(fallos ? "HAY %d FALLOS\n" : "palabra.h: todas las pruebas pasan\n", fallos);
  return fallos != 0;
}
