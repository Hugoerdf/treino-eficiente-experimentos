// FORJA kernel v2: matmul FP32, packing de B em paineis de 32 colunas +
// microkernel AVX-512/FMA 8 linhas x 32 colunas (requer AVX-512F; n multiplo de 32).
// Comparado no mesmo processo contra o kernel ingenuo ikj (bench.cpp original).
#include <bits/stdc++.h>
#include <immintrin.h>
using namespace std;

// --- ingenuo (identico ao bench.cpp) ---
static void naive(const float* a, const float* b, float* c, int n) {
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < n; i++)
    for (int k = 0; k < n; k++) {
      float aik = a[i * n + k];
      for (int j = 0; j < n; j++) c[i * n + j] += aik * b[k * n + j];
    }
}

// --- otimizado: blocos de colunas de 16, B empacotado [k][16], 4 linhas por vez ---
// Requer n multiplo de 16 (1024 e 384 servem). Fallback ingenuo caso contrario.
static void opt(const float* __restrict__ a, const float* __restrict__ b,
                float* __restrict__ c, int n) {
  if (n % 32 != 0) { naive(a, b, c, n); return; }
  const int JB = 32;
  // Empacota B inteiro por paineis de 16 colunas: bp[(j0/JB)*n*JB + k*JB + jj]
  vector<float> bp((size_t)n * n);
  #pragma omp parallel for schedule(static)
  for (int j0 = 0; j0 < n; j0 += JB) {
    float* dst = &bp[(size_t)(j0 / JB) * n * JB];
    for (int k = 0; k < n; k++)
      memcpy(dst + (size_t)k * JB, b + (size_t)k * n + j0, JB * sizeof(float));
  }
  #pragma omp parallel for schedule(static)
  for (int i0 = 0; i0 < n; i0 += 8) {
    for (int j0 = 0; j0 < n; j0 += JB) {
      const float* panel = &bp[(size_t)(j0 / JB) * n * JB];
      __m512 acc[8][2];
      for (int r = 0; r < 8; r++) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
      for (int k = 0; k < n; k++) {
        __m512 b0 = _mm512_loadu_ps(panel + (size_t)k * JB);
        __m512 b1 = _mm512_loadu_ps(panel + (size_t)k * JB + 16);
        #pragma GCC unroll 8
        for (int r = 0; r < 8; r++) {
          __m512 av = _mm512_set1_ps(a[(size_t)(i0 + r) * n + k]);
          acc[r][0] = _mm512_fmadd_ps(av, b0, acc[r][0]);
          acc[r][1] = _mm512_fmadd_ps(av, b1, acc[r][1]);
        }
      }
      for (int r = 0; r < 8; r++) {
        float* crow = c + (size_t)(i0 + r) * n + j0;
        _mm512_storeu_ps(crow,     _mm512_add_ps(_mm512_loadu_ps(crow),     acc[r][0]));
        _mm512_storeu_ps(crow + 16, _mm512_add_ps(_mm512_loadu_ps(crow + 16), acc[r][1]));
      }
    }
  }
}

static double bench(void (*fn)(const float*, const float*, float*, int),
                    const vector<float>& a, const vector<float>& b,
                    vector<float>& c, int n, int reps) {
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    fill(c.begin(), c.end(), 0.0f);
    auto t0 = chrono::high_resolution_clock::now();
    fn(a.data(), b.data(), c.data(), n);
    auto t1 = chrono::high_resolution_clock::now();
    best = min(best, chrono::duration<double>(t1 - t0).count());
  }
  return best;
}

int main() {
  mt19937 rng(42);
  uniform_real_distribution<float> dist(-1.0f, 1.0f);
  // Correcao em matriz aleatoria 256x256
  {
    int n = 256;
    vector<float> a(n * n), b(n * n), c1(n * n, 0), c2(n * n, 0);
    for (auto& x : a) x = dist(rng);
    for (auto& x : b) x = dist(rng);
    naive(a.data(), b.data(), c1.data(), n);
    opt(a.data(), b.data(), c2.data(), n);
    double maxerr = 0;
    for (size_t i = 0; i < c1.size(); i++) maxerr = max(maxerr, (double)fabs(c1[i] - c2[i]));
    printf("CORRECAO n=256 aleatorio: erro_max=%.3e\n", maxerr);
    if (maxerr > 1e-3) { printf("FALHOU\n"); return 1; }
  }
  for (int n : {384, 1024}) {
    vector<float> a((size_t)n * n), b((size_t)n * n), c((size_t)n * n);
    for (auto& x : a) x = dist(rng);
    for (auto& x : b) x = dist(rng);
    double tn = bench(naive, a, b, c, n, 5);
    double sum_n = 0; for (float x : c) sum_n += x;
    double to = bench(opt, a, b, c, n, 20);
    double sum_o = 0; for (float x : c) sum_o += x;
    double gf = 2.0 * n * n * n / 1e9;
    printf("n=%d ingenuo %.4fs %.1f GFLOPS | otimizado %.4fs %.1f GFLOPS | ganho %.2fx | soma_ingenua=%.2f soma_otimizada=%.2f\n",
           n, tn, gf / tn, to, gf / to, tn / to, sum_n, sum_o);
  }
  return 0;
}
