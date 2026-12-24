// FORJA v5 (base v4 GEMM) — GEMM generalizado para formas reais de Transformer + dispatch.
//
// Avanco sobre a v3 (que so fazia quadradas multiplas de 32):
//  - C[MxN] = A[MxK] * B[KxN] para M,N,K arbitrarios (bordas com zero-padding)
//  - transA / transB (backward: dX = dY*W^T, dW = X^T*dY)
//  - batched (atencao: 48 cabecas/batch de uma vez, paralelismo achatado)
//  - dispatch em runtime por CPUID: BF16 (AVX512-BF16) -> FP32 AVX-512 -> escalar
//    FORJA_FORCE=bf16|fp32|scalar forca um caminho (teste do fallback)
//  - B pre-empacotado reutilizavel (peso)
// Compilar SEM -march=native (senao o fallback escalar pode emitir AVX-512):
//  g++ -O3 -march=x86-64-v2 -fopenmp forja_v4.cpp -o forja_v4
// Os kernels vetoriais usam __attribute__((target(...))) proprio.
#include <bits/stdc++.h>
#include <immintrin.h>
#include <cpuid.h>
#include <omp.h>
using namespace std;

static const int MR = 8, NR = 32;

// Scratch reutilizado: pools FORA das funcoes target(avx512...) e noinline.
// thread_local dentro de funcao target faz o g++ do runner explodir na
// compilacao (>1h preso); helpers simples compilam em segundos.
__attribute__((noinline)) static vector<float>& scratch_f32() {
  thread_local vector<float> pool[4]; thread_local int prof = 0;
  return pool[prof++ & 3];
}
__attribute__((noinline)) static void scratch_u32(vector<uint32_t>*& a, vector<uint32_t>*& b) {
  thread_local vector<uint32_t> poolA[4], poolB[4]; thread_local int prof = 0;
  int sl = prof++ & 3; a = &poolA[sl]; b = &poolB[sl];
}

// ---------------- deteccao de CPU ----------------
struct CpuFeat { bool avx512f=false, avx512bw=false, bf16=false, fma=false, oszmm=false; };
static CpuFeat detect_cpu() {
  CpuFeat f;
  unsigned eax, ebx, ecx, edx;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return f;
  f.fma = ecx & bit_FMA;
  bool osxsave = ecx & bit_OSXSAVE;
  if (osxsave) {
    unsigned xcr0_lo, xcr0_hi;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    // xmm(1) ymm(2) opmask(5) zmm_hi256(6) hi16_zmm(7)
    f.oszmm = (xcr0_lo & 0xE6) == 0xE6;
  }
  unsigned maxleaf = __get_cpuid_max(0, nullptr);
  if (maxleaf >= 7) {
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    f.avx512f  = ebx & bit_AVX512F;
    f.avx512bw = ebx & bit_AVX512BW;
    __cpuid_count(7, 1, eax, ebx, ecx, edx);
    f.bf16 = eax & (1u << 5); // AVX512_BF16
  }
  return f;
}
static bool cpu_avx512fma() {
  CpuFeat f = detect_cpu();
  return f.avx512f && f.fma && f.oszmm;
}
static bool cpu_bf16_caps() {
  CpuFeat f = detect_cpu();
  return f.avx512f && f.avx512bw && f.bf16 && f.oszmm;
}
enum class Path { BF16, FP32, SCALAR };
static Path resolve_path() {
  const char* force = getenv("FORJA_FORCE");
  CpuFeat f = detect_cpu();
  bool can_bf16 = f.avx512f && f.avx512bw && f.bf16 && f.oszmm;
  bool can_fp32 = f.avx512f && f.fma && f.oszmm;
  if (force) {
    if (!strcmp(force, "scalar")) return Path::SCALAR;
    if (!strcmp(force, "fp32") && can_fp32) return Path::FP32;
    if (!strcmp(force, "bf16") && can_bf16) return Path::BF16;
    fprintf(stderr, "[forja] FORJA_FORCE=%s nao suportado nesta CPU, usando auto\n", force);
  }
  if (can_bf16) return Path::BF16;
  if (can_fp32) return Path::FP32;
  return Path::SCALAR;
}

// ---------------- acesso com transposicao ----------------
// A logico MxK: transA ? a[k*M + i] : a[i*K + k]
// B logico KxN: transB ? b[j*K + k] : b[k*N + j]
static inline float a_at(const float* a, int i, int k, int M, int K, bool t) {
  return t ? a[(size_t)k * M + i] : a[(size_t)i * K + k];
}
static inline float b_at(const float* b, int k, int j, int K, int N, bool t) {
  return t ? b[(size_t)j * K + k] : b[(size_t)k * N + j];
}

// ---------------- escalar (fallback final, pior maquina) ----------------
// Ordem ikj (!tB) / dot sequencial (tB,!tA): por elemento c[i][j] as
// somas entram na mesma ordem k=0..K-1 que no ijk ingenuo original,
// logo resultado bitwise identico; so muda o padrao de acesso a memoria
// (linhas sequenciais, auto-vetorizavel SSE2 do x86-64-v2).
static void gemm_scalar(const float* a, const float* b, float* c,
                        int M, int N, int K, bool tA, bool tB) {
  if (!tB) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
      float* crow = c + (size_t)i * N;
      for (int j = 0; j < N; j++) crow[j] = 0.0f;
      for (int k = 0; k < K; k++) {
        float aik = tA ? a[(size_t)k * M + i] : a[(size_t)i * K + k];
        const float* brow = b + (size_t)k * N;
        for (int j = 0; j < N; j++) crow[j] += aik * brow[j];
      }
    }
  } else if (!tA) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
      const float* arow = a + (size_t)i * K;
      for (int j = 0; j < N; j++) {
        const float* brow = b + (size_t)j * K;
        float s = 0;
        for (int k = 0; k < K; k++) s += arow[k] * brow[k];
        c[(size_t)i * N + j] = s;
      }
    }
  } else { // tA && tB: nao usado no loop; generico correto
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        float s = 0;
        for (int k = 0; k < K; k++) s += a_at(a, i, k, M, K, tA) * b_at(b, k, j, K, N, tB);
        c[(size_t)i * N + j] = s;
      }
  }
}

// ---------------- FP32 AVX-512 generalizado (v2 + bordas/trans) ----------------
// B empacotado em paineis NR com zero-padding: bp[np][k][jj]
static void packB_fp32(const float* b, float* bp, int K, int N, bool tB) {
  int np = (N + NR - 1) / NR;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < np; p++) {
    float* dst = bp + (size_t)p * K * NR;
    for (int k = 0; k < K; k++)
      for (int jj = 0; jj < NR; jj++) {
        int j = p * NR + jj;
        dst[(size_t)k * NR + jj] = (j < N) ? b_at(b, k, j, K, N, tB) : 0.0f;
      }
  }
}
template<bool TA>
__attribute__((target("avx512f,fma")))
static void gemm_fp32_core(const float* a, const float* bp, float* c,
                           int M, int N, int K) {
  int np = (N + NR - 1) / NR;
  int mp = (M + MR - 1) / MR;
  #pragma omp parallel for schedule(static) collapse(2)
  for (int pi = 0; pi < mp; pi++) {
    for (int pj = 0; pj < np; pj++) {
      int i0 = pi * MR, j0 = pj * NR;
      int rows = min(MR, M - i0), cols = min(NR, N - j0);
      const float* panel = bp + (size_t)pj * K * NR;
      __m512 acc[MR][2];
      for (int r = 0; r < MR; r++) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
      for (int k = 0; k < K; k++) {
        __m512 b0 = _mm512_loadu_ps(panel + (size_t)k * NR);
        __m512 b1 = _mm512_loadu_ps(panel + (size_t)k * NR + 16);
        for (int r = 0; r < rows; r++) {
          __m512 av = _mm512_set1_ps(TA ? a[(size_t)k * M + i0 + r] : a[(size_t)(i0 + r) * K + k]);
          acc[r][0] = _mm512_fmadd_ps(av, b0, acc[r][0]);
          acc[r][1] = _mm512_fmadd_ps(av, b1, acc[r][1]);
        }
      }
      if (cols == NR) {
        for (int r = 0; r < rows; r++) {
          float* crow = c + (size_t)(i0 + r) * N + j0;
          _mm512_storeu_ps(crow, acc[r][0]);
          _mm512_storeu_ps(crow + 16, acc[r][1]);
        }
      } else {
        alignas(64) float tmp[MR][NR];
        for (int r = 0; r < rows; r++) {
          _mm512_store_ps(tmp[r], acc[r][0]);
          _mm512_store_ps(tmp[r] + 16, acc[r][1]);
          memcpy(c + (size_t)(i0 + r) * N + j0, tmp[r], cols * sizeof(float));
        }
      }
    }
  }
}
static void gemm_fp32(const float* a, const float* b, float* c,
                      int M, int N, int K, bool tA, bool tB,
                      const float* bp_pre = nullptr) {
  int np = (N + NR - 1) / NR;
  vector<float>& bp=scratch_f32();
  const float* bpp = bp_pre;
  if (!bpp) { if (bp.size() < (size_t)np * K * NR) bp.resize((size_t)np * K * NR); packB_fp32(b, bp.data(), K, N, tB); bpp = bp.data(); }
  if (tA) gemm_fp32_core<true>(a, bpp, c, M, N, K); else gemm_fp32_core<false>(a, bpp, c, M, N, K);
}

// ---------------- BF16 generalizado ----------------
static inline uint16_t f2bf(float x) { // round-to-nearest-even
  uint32_t u; memcpy(&u, &x, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
// ap[mp][r][kk] = par BF16 (A[i0+r][2kk], A[i0+r][2kk+1]), zero nas bordas
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void packA_bf16_vec(const float* a, uint32_t* ap, int M, int K) {
  int mp = (M + MR - 1) / MR, K2 = (K + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < mp; p++) {
    for (int r = 0; r < MR; r++) {
      int i = p * MR + r;
      uint32_t* dst = ap + ((size_t)p * MR + r) * K2;
      if (i >= M) { memset(dst, 0, K2 * 4); continue; }
      const float* row = a + (size_t)i * K;
      int kk = 0;
      for (; kk + 8 <= K2 && 2 * kk + 16 <= K; kk += 8) {
        __m512 v = _mm512_loadu_ps(row + 2 * kk);
        __m256bh h = _mm512_cvtneps_pbh(v); // 16 bf16 = 8 pares
        _mm256_storeu_si256((__m256i*)(dst + kk), (__m256i)h);
      }
      for (; kk < K2; kk++) {
        uint16_t lo = f2bf(row[2 * kk]);
        uint16_t hi = (2 * kk + 1 < K) ? f2bf(row[2 * kk + 1]) : 0;
        dst[kk] = (uint32_t)lo | ((uint32_t)hi << 16);
      }
    }
  }
}
static void packA_bf16(const float* a, uint32_t* ap, int M, int K, bool tA) {
  if (!tA && detect_cpu().bf16) { packA_bf16_vec(a, ap, M, K); return; }
  int mp = (M + MR - 1) / MR, K2 = (K + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < mp; p++)
    for (int r = 0; r < MR; r++) {
      int i = p * MR + r;
      uint32_t* dst = ap + ((size_t)p * MR + r) * K2;
      for (int kk = 0; kk < K2; kk++) {
        uint16_t lo = 0, hi = 0;
        if (i < M) {
          lo = f2bf(a_at(a, i, 2 * kk, M, K, tA));
          if (2 * kk + 1 < K) hi = f2bf(a_at(a, i, 2 * kk + 1, M, K, tA));
        }
        dst[kk] = (uint32_t)lo | ((uint32_t)hi << 16);
      }
    }
}
// bp[np][kk][jj] = par BF16 (B[2kk][j0+jj], B[2kk+1][j0+jj]), zero nas bordas
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void packB_bf16_vec(const float* b, uint32_t* bp, int K, int N) {
  int np = (N + NR - 1) / NR, K2 = (K + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < np; p++) {
    int j0 = p * NR;
    uint32_t* dst = bp + (size_t)p * K2 * NR;
    for (int kk = 0; kk < K2; kk++) {
      uint32_t* d = dst + (size_t)kk * NR;
      if (j0 + NR <= N && 2 * kk + 1 < K) {
        for (int half = 0; half < 2; half++) {
          __m256bh lo = _mm512_cvtneps_pbh(_mm512_loadu_ps(b + (size_t)(2*kk)   * N + j0 + half*16));
          __m256bh hi = _mm512_cvtneps_pbh(_mm512_loadu_ps(b + (size_t)(2*kk+1) * N + j0 + half*16));
          __m512i pair = _mm512_or_si512(_mm512_cvtepu16_epi32((__m256i)lo),
                                         _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)hi), 16));
          _mm512_storeu_si512(d + half * 16, pair);
        }
      } else {
        for (int jj = 0; jj < NR; jj++) {
          int j = j0 + jj; uint16_t lo = 0, hi = 0;
          if (j < N) {
            lo = f2bf(b[(size_t)(2*kk) * N + j]);
            if (2 * kk + 1 < K) hi = f2bf(b[(size_t)(2*kk+1) * N + j]);
          }
          d[jj] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
      }
    }
  }
}
static void packB_bf16(const float* b, uint32_t* bp, int K, int N, bool tB) {
  if (!tB && detect_cpu().bf16) { packB_bf16_vec(b, bp, K, N); return; }
  int np = (N + NR - 1) / NR, K2 = (K + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < np; p++) {
    uint32_t* dst = bp + (size_t)p * K2 * NR;
    for (int kk = 0; kk < K2; kk++)
      for (int jj = 0; jj < NR; jj++) {
        int j = p * NR + jj;
        uint16_t lo = 0, hi = 0;
        if (j < N) {
          lo = f2bf(b_at(b, 2 * kk, j, K, N, tB));
          if (2 * kk + 1 < K) hi = f2bf(b_at(b, 2 * kk + 1, j, K, N, tB));
        }
        dst[(size_t)kk * NR + jj] = (uint32_t)lo | ((uint32_t)hi << 16);
      }
  }
}
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void bf16_tile(const uint32_t* apanel, const uint32_t* bpanel, float* c,
                      int M, int N, int K2, int i0, int j0) {
  int rows = min(MR, M - i0), cols = min(NR, N - j0);
  __m512 acc[MR][2];
  for (int r = 0; r < MR; r++) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  for (int kk = 0; kk < K2; kk++) {
    __m512bh b0 = (__m512bh)_mm512_loadu_si512(bpanel + (size_t)kk * NR);
    __m512bh b1 = (__m512bh)_mm512_loadu_si512(bpanel + (size_t)kk * NR + 16);
    #pragma GCC unroll 8
    for (int r = 0; r < MR; r++) {
      __m512bh av = (__m512bh)_mm512_set1_epi32((int)apanel[(size_t)r * K2 + kk]);
      acc[r][0] = _mm512_dpbf16_ps(acc[r][0], av, b0);
      acc[r][1] = _mm512_dpbf16_ps(acc[r][1], av, b1);
    }
  }
  if (cols == NR) {
    for (int r = 0; r < rows; r++) {
      float* crow = c + (size_t)(i0 + r) * N + j0;
      _mm512_storeu_ps(crow, acc[r][0]);
      _mm512_storeu_ps(crow + 16, acc[r][1]);
    }
  } else {
    alignas(64) float tmp[MR][NR];
    for (int r = 0; r < rows; r++) {
      _mm512_store_ps(tmp[r], acc[r][0]);
      _mm512_store_ps(tmp[r] + 16, acc[r][1]);
      memcpy(c + (size_t)(i0 + r) * N + j0, tmp[r], cols * sizeof(float));
    }
  }
}
static void gemm_bf16(const float* a, const float* b, float* c,
                      int M, int N, int K, bool tA, bool tB,
                      const uint32_t* bp_pre = nullptr) {
  int mp = (M + MR - 1) / MR, np = (N + NR - 1) / NR, K2 = (K + 1) / 2;
  vector<uint32_t> *pa,*pb; scratch_u32(pa,pb); vector<uint32_t>& ap=*pa; vector<uint32_t>& bp=*pb;
  if (ap.size() < (size_t)mp * K2 * MR) ap.resize((size_t)mp * K2 * MR);
  packA_bf16(a, ap.data(), M, K, tA);
  const uint32_t* bpp = bp_pre;
  if (!bpp) { if (bp.size() < (size_t)np * K2 * NR) bp.resize((size_t)np * K2 * NR); packB_bf16(b, bp.data(), K, N, tB); bpp = bp.data(); }
  #pragma omp parallel for schedule(static) collapse(2)
  for (int pi = 0; pi < mp; pi++)
    for (int pj = 0; pj < np; pj++)
      bf16_tile(ap.data() + (size_t)pi * K2 * MR, bpp + (size_t)pj * K2 * NR,
                c, M, N, K2, pi * MR, pj * NR);
}
// Batched: batch matrizes M x K x N com strides (em elementos). Paralelismo
// achatado batch x tiles — essencial nas formas pequenas da atencao.
static void gemm_bf16_batched(const float* a, const float* b, float* c, int batch,
                              int M, int N, int K, bool tA, bool tB,
                              size_t sa, size_t sb, size_t sc) {
  int mp = (M + MR - 1) / MR, np = (N + NR - 1) / NR, K2 = (K + 1) / 2;
  vector<uint32_t> *pa,*pb; scratch_u32(pa,pb); vector<uint32_t>& ap=*pa; vector<uint32_t>& bp=*pb;
  if (ap.size() < (size_t)batch * mp * K2 * MR) ap.resize((size_t)batch * mp * K2 * MR);
  if (bp.size() < (size_t)batch * np * K2 * NR) bp.resize((size_t)batch * np * K2 * NR);
  #pragma omp parallel for schedule(static)
  for (int bt = 0; bt < batch; bt++) {
    packA_bf16(a + bt * sa, ap.data() + (size_t)bt * mp * K2 * MR, M, K, tA);
    packB_bf16(b + bt * sb, bp.data() + (size_t)bt * np * K2 * NR, K, N, tB);
  }
  #pragma omp parallel for schedule(static) collapse(3)
  for (int bt = 0; bt < batch; bt++)
    for (int pi = 0; pi < mp; pi++)
      for (int pj = 0; pj < np; pj++)
        bf16_tile(ap.data() + ((size_t)bt * mp + pi) * K2 * MR,
                  bp.data() + ((size_t)bt * np + pj) * K2 * NR,
                  c + bt * sc, M, N, K2, pi * MR, pj * NR);
}

static Path calibrated_path();
// ---------------- API com dispatch ----------------
static void forja_gemm(const float* a, const float* b, float* c,
                       int M, int N, int K, bool tA = false, bool tB = false) {
  static Path p = calibrated_path();
  if (p == Path::BF16) gemm_bf16(a, b, c, M, N, K, tA, tB);
  else if (p == Path::FP32) gemm_fp32(a, b, c, M, N, K, tA, tB);
  else gemm_scalar(a, b, c, M, N, K, tA, tB);
}

// ================= FORJA v5: fundidos + atencao + dispatch calibrado =================
// exp vetorial (Cephes, erro ~1 ulp p/ |x| moderado)
__attribute__((target("avx512f,fma")))
static inline __m512 exp_ps(__m512 x) {
  x = _mm512_min_ps(x, _mm512_set1_ps(87.0f));
  x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
  const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
  const __m512 c1 = _mm512_set1_ps(0.6931471805599453f);
  __m512 fx = _mm512_floor_ps(_mm512_mul_ps(x, log2e));
  __m512 r = _mm512_fnmadd_ps(fx, c1, x); // x - fx*ln2
  // polinomio exp(r), r em [0,ln2)
  __m512 p = _mm512_set1_ps(1.0f/5040.0f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/720.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/120.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/24.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/6.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  __m512i e = _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127));
  __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(e, 23));
  return _mm512_mul_ps(p, pow2);
}
__attribute__((target("avx512f,fma")))
static inline float hsum_ps(__m512 v) { return _mm512_reduce_add_ps(v); }
__attribute__((target("avx512f,fma")))
static inline float hmax_ps(__m512 v) { return _mm512_reduce_max_ps(v); }

// ---- 1) residual-add + LayerNorm fundido, d=384, linha em registos ----
// y = LN(x+r)*gamma+beta ; res_out = x+r (necessario p/ proximo residual)
// Saida opcional BF16 empacotada no layout do packA do GEMM (stream de pares):
// ybf[mp][r][kk], mp=M/8 blocos — elimina o packA da proxima GEMM.
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void fused_add_ln_384(const float* x, const float* r, float* res_out,
                             float* y, uint32_t* ybf,
                             const float* gamma, const float* beta,
                             int M, float eps) {
  const int D = 384, NV = D / 16;
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* xr = x + (size_t)i * D;
    const float* rr = r + (size_t)i * D;
    __m512 v[24];
    __m512 s = _mm512_setzero_ps(), sq = _mm512_setzero_ps();
    for (int k = 0; k < NV; k++) {
      v[k] = _mm512_add_ps(_mm512_loadu_ps(xr + 16*k), _mm512_loadu_ps(rr + 16*k));
      s = _mm512_add_ps(s, v[k]);
      sq = _mm512_fmadd_ps(v[k], v[k], sq);
    }
    float mean = hsum_ps(s) / D;
    float var = hsum_ps(sq) / D - mean * mean;
    float inv = 1.0f / sqrtf(var + eps);
    __m512 mv = _mm512_set1_ps(mean), iv = _mm512_set1_ps(inv);
    float* ro = res_out + (size_t)i * D;
    float* yo = y + (size_t)i * D;
    for (int k = 0; k < NV; k++) {
      _mm512_storeu_ps(ro + 16*k, v[k]);
      __m512 n = _mm512_mul_ps(_mm512_sub_ps(v[k], mv), iv);
      __m512 out = _mm512_fmadd_ps(n, _mm512_loadu_ps(gamma + 16*k),
                                   _mm512_loadu_ps(beta + 16*k));
      if (y) _mm512_storeu_ps(yo + 16*k, out);
      if (ybf) {
        // layout packA: bloco mp=i/8, linha r=i%8, K2=192 pares contiguos
        uint32_t* dst = ybf + ((size_t)(i / MR) * MR + (i % MR)) * (D / 2);
        _mm256_storeu_si256((__m256i*)(dst + 8*k), (__m256i)_mm512_cvtneps_pbh(out));
      }
    }
  }
}
// referencia nao-fundida: add e LN em kernels/regioes paralelas separadas
__attribute__((target("avx512f,fma")))
static void unfused_add_ln(const float* x, const float* r, float* res_out,
                           float* y, const float* gamma, const float* beta,
                           int M, int D, float eps) {
  size_t n = (size_t)M * D;
  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; i += 16)
    _mm512_storeu_ps(res_out + i, _mm512_add_ps(_mm512_loadu_ps(x+i), _mm512_loadu_ps(r+i)));
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* ro = res_out + (size_t)i * D;
    __m512 s = _mm512_setzero_ps(), sq = _mm512_setzero_ps();
    for (int k = 0; k < D; k += 16) {
      __m512 v = _mm512_loadu_ps(ro + k);
      s = _mm512_add_ps(s, v); sq = _mm512_fmadd_ps(v, v, sq);
    }
    float mean = hsum_ps(s) / D, var = hsum_ps(sq) / D - mean*mean;
    float inv = 1.0f / sqrtf(var + eps);
    __m512 mv = _mm512_set1_ps(mean), iv = _mm512_set1_ps(inv);
    float* yo = y + (size_t)i * D;
    for (int k = 0; k < D; k += 16) {
      __m512 nn = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(ro+k), mv), iv);
      _mm512_storeu_ps(yo + k, _mm512_fmadd_ps(nn, _mm512_loadu_ps(gamma+k),
                                               _mm512_loadu_ps(beta+k)));
    }
  }
}
// GELU tanh-approx fundido com saida BF16 empacotada (layout packA, D=1536)
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static inline __m512 gelu_tanh_ps(__m512 x) {
  const __m512 c = _mm512_set1_ps(0.7978845608028654f);
  __m512 x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
  __m512 z = _mm512_mul_ps(c, _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), x3, x));
  __m512 e = exp_ps(_mm512_mul_ps(_mm512_set1_ps(2.0f), z));
  __m512 t = _mm512_sub_ps(_mm512_set1_ps(1.0f),
             _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(e, _mm512_set1_ps(1.0f))));
  return _mm512_mul_ps(_mm512_set1_ps(0.5f),
                       _mm512_mul_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0f), t)));
}
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void fused_gelu_bf16_vec(const float* x, float* y, uint32_t* ybf, int M, int D) {
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* xr = x + (size_t)i * D;
    float* yo = y + (size_t)i * D;
    uint32_t* dst = ybf ? ybf + ((size_t)(i / MR) * MR + (i % MR)) * (D / 2) : nullptr;
    for (int k = 0; k < D; k += 16) {
      __m512 g = gelu_tanh_ps(_mm512_loadu_ps(xr + k));
      _mm512_storeu_ps(yo + k, g);
      if (dst) _mm256_storeu_si256((__m256i*)(dst + k/2), (__m256i)_mm512_cvtneps_pbh(g));
    }
  }
}

// GELU sem BF16: variante AVX-512F (maquina FP32 sem BF16) e escalar
// (pior maquina / FORJA_FORCE=scalar). Wrapper mantem o nome historico.
__attribute__((target("avx512f,fma")))
static inline __m512 gelu_tanh_ps_f32(__m512 x) {
  const __m512 c = _mm512_set1_ps(0.7978845608028654f);
  __m512 x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
  __m512 z = _mm512_mul_ps(c, _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), x3, x));
  __m512 e = exp_ps(_mm512_mul_ps(_mm512_set1_ps(2.0f), z));
  __m512 t = _mm512_sub_ps(_mm512_set1_ps(1.0f),
             _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(e, _mm512_set1_ps(1.0f))));
  return _mm512_mul_ps(_mm512_set1_ps(0.5f),
                       _mm512_mul_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0f), t)));
}
__attribute__((target("avx512f,fma")))
static void fused_gelu_f32(const float* x, float* y, int M, int D) {
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* xr = x + (size_t)i * D;
    float* yo = y + (size_t)i * D;
    for (int k = 0; k < D; k += 16)
      _mm512_storeu_ps(yo + k, gelu_tanh_ps_f32(_mm512_loadu_ps(xr + k)));
  }
}
static void fused_gelu_scalar(const float* x, float* y, uint32_t* ybf, int M, int D) {
  const float c = 0.7978845608028654f;
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* xr = x + (size_t)i * D;
    float* yo = y + (size_t)i * D;
    for (int k = 0; k < D; k++) {
      float v = xr[k];
      float z = c * (v + 0.044715f * v * v * v);
      yo[k] = 0.5f * v * (1.0f + tanhf(z));
    }
    if (ybf) {
      uint32_t* dst = ybf + ((size_t)(i / MR) * MR + (i % MR)) * (D / 2);
      for (int kk = 0; kk < D / 2; kk++)
        dst[kk] = (uint32_t)f2bf(yo[2*kk]) | ((uint32_t)f2bf(yo[2*kk+1]) << 16);
    }
  }
}
static void fused_gelu_bf16(const float* x, float* y, uint32_t* ybf, int M, int D) {
  if (calibrated_path() == Path::SCALAR) fused_gelu_scalar(x, y, ybf, M, D);
  else if (cpu_bf16_caps()) fused_gelu_bf16_vec(x, y, ybf, M, D);
  else fused_gelu_f32(x, y, M, D); // pack BF16 nao usado no caminho FP32
}

// ---- 2) atencao fundida FP32: QK^T + softmax online + PV, causal ----
// Q,K,V: [H][T][dh], H=48 (8 batch x 6 cabecas), T=128, dh=64, escala 1/8.
// Bloco de 4 queries; tiles de 16 chaves; KT transposto por cabeca em stack.
__attribute__((target("avx512f,fma")))
static void attn_fused_fp32(const float* Q, const float* K, const float* V,
                            float* O, int H, int T, int dh) {
  const float scale = 1.0f / sqrtf((float)dh);
  #pragma omp parallel for schedule(static)
  for (int h = 0; h < H; h++) {
    const float* Qh = Q + (size_t)h * T * dh;
    const float* Kh = K + (size_t)h * T * dh;
    const float* Vh = V + (size_t)h * T * dh;
    float* Oh = O + (size_t)h * T * dh;
    alignas(64) float KT[64 * 128];
    for (int j = 0; j < T; j++)
      for (int k = 0; k < dh; k++) KT[(size_t)k * T + j] = Kh[(size_t)j * dh + k];
    for (int q0 = 0; q0 < T; q0 += 4) {
      __m512 out[4][4];
      for (int r = 0; r < 4; r++) for (int d = 0; d < 4; d++) out[r][d] = _mm512_setzero_ps();
      float m[4] = {-1e30f,-1e30f,-1e30f,-1e30f}, l[4] = {0,0,0,0};
      for (int j0 = 0; j0 < T; j0 += 16) {
        __m512 sc[4];
        for (int r = 0; r < 4; r++) sc[r] = _mm512_setzero_ps();
        for (int k = 0; k < dh; k++) {
          __m512 kv = _mm512_loadu_ps(KT + (size_t)k * T + j0);
          for (int r = 0; r < 4; r++)
            sc[r] = _mm512_fmadd_ps(_mm512_set1_ps(Qh[(size_t)(q0+r)*dh + k]), kv, sc[r]);
        }
        alignas(64) float P[4][16];
        for (int r = 0; r < 4; r++) {
          sc[r] = _mm512_mul_ps(sc[r], _mm512_set1_ps(scale));
          if (j0 + 15 > q0 + r) { // tile parcial: mascara causal
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, sc[r]);
            for (int j = 0; j < 16; j++) if (j0 + j > q0 + r) tmp[j] = -1e30f;
            sc[r] = _mm512_load_ps(tmp);
          }
          float mnew = max(m[r], hmax_ps(sc[r]));
          float alpha = expf(m[r] - mnew);
          for (int d = 0; d < 4; d++) out[r][d] = _mm512_mul_ps(out[r][d], _mm512_set1_ps(alpha));
          __m512 p = exp_ps(_mm512_sub_ps(sc[r], _mm512_set1_ps(mnew)));
          _mm512_store_ps(P[r], p);
          l[r] = l[r] * alpha + hsum_ps(p);
          m[r] = mnew;
        }
        for (int j = 0; j < 16; j++) {
          const float* vrow = Vh + (size_t)(j0 + j) * dh;
          __m512 vv[4];
          for (int d = 0; d < 4; d++) vv[d] = _mm512_loadu_ps(vrow + 16*d);
          for (int r = 0; r < 4; r++) {
            __m512 pv = _mm512_set1_ps(P[r][j]);
            for (int d = 0; d < 4; d++) out[r][d] = _mm512_fmadd_ps(pv, vv[d], out[r][d]);
          }
        }
      }
      for (int r = 0; r < 4; r++) {
        __m512 iv = _mm512_set1_ps(1.0f / l[r]);
        for (int d = 0; d < 4; d++)
          _mm512_storeu_ps(Oh + (size_t)(q0+r)*dh + 16*d, _mm512_mul_ps(out[r][d], iv));
      }
    }
  }
}
// caminho v4 p/ comparacao: batched BF16 scores + softmax escalar + batched BF16 PV
static void attn_v4_bf16(const float* Q, const float* K, const float* V,
                         float* O, int H, int T, int dh, float* S) {
  float scale = 1.0f / sqrtf((float)dh);
  gemm_bf16_batched(Q, K, S, H, T, T, dh, false, true,
                    (size_t)T*dh, (size_t)T*dh, (size_t)T*T);
  #pragma omp parallel for schedule(static)
  for (int h = 0; h < H; h++)
    for (int i = 0; i < T; i++) {
      float* s = S + ((size_t)h * T + i) * T;
      float mx = -1e30f;
      for (int j = 0; j <= i; j++) { s[j] *= scale; mx = max(mx, s[j]); }
      float sum = 0;
      for (int j = 0; j < T; j++) {
        s[j] = (j <= i) ? expf(s[j] - mx) : 0.0f;
        sum += s[j];
      }
      for (int j = 0; j < T; j++) s[j] /= sum;
    }
  gemm_bf16_batched(S, V, O, H, T, dh, T, false, false,
                    (size_t)T*T, (size_t)T*dh, (size_t)T*dh);
}

// ---- 3) dispatch calibrado: CPUID + microbench BF16 vs FP32 ----
// Runners observados: classe onde BF16 autocast ~3,5x mais lento que FP32
// (sem AVX512-BF16 util / fallback). CPUID ja protege; calibracao cobre
// CPU com flag mas throughput pobre (emulacao/microcodigo).
static double calib_gemm_gflops(bool bf16) {
  const int M=512,N=512,K=384;
  vector<float> a((size_t)M*K,0.01f), b((size_t)K*N,0.01f), c((size_t)M*N);
  auto run=[&]{ if(bf16) gemm_bf16(a.data(),b.data(),c.data(),M,N,K,false,false);
                else gemm_fp32(a.data(),b.data(),c.data(),M,N,K,false,false); };
  run();
  double best=1e30;
  for(int i=0;i<5;i++){auto t0=chrono::high_resolution_clock::now();run();
    best=min(best,chrono::duration<double>(chrono::high_resolution_clock::now()-t0).count());}
  volatile float sink=c[0]; (void)sink;
  return 2.0*M*N*K/best/1e9;
}
struct Dispatch { Path path; double bf_gf, fp_gf; const char* motivo; };
static Dispatch resolve_dispatch_calibrado() {
  const char* force = getenv("FORJA_FORCE");
  CpuFeat f = detect_cpu();
  bool can_bf16 = f.avx512f && f.avx512bw && f.bf16 && f.oszmm;
  bool can_fp32 = f.avx512f && f.fma && f.oszmm;
  if (force && !strcmp(force, "scalar")) return {Path::SCALAR, 0, 0, "forcado scalar"};
  if (force && !strcmp(force, "fp32") && can_fp32) return {Path::FP32, 0, 0, "forcado fp32"};
  if (force && !strcmp(force, "bf16") && can_bf16) return {Path::BF16, 0, 0, "forcado bf16"};
  if (!can_fp32) return {Path::SCALAR, 0, 0, "sem AVX-512/FMA/OSZMM"};
  if (!can_bf16) return {Path::FP32, 0, 0, "sem AVX512-BF16 (classe lenta observada)"};
  double bf = 0, fp = 0; // melhor de 3 intercalado: contencao nao decide dispatch
  for (int i = 0; i < 3; i++) { bf = max(bf, calib_gemm_gflops(true)); fp = max(fp, calib_gemm_gflops(false)); }
  double limiar = 1.2;
  if (const char* e = getenv("FORJA_BF16_LIMIAR")) limiar = atof(e);
  if (bf >= limiar * fp) return {Path::BF16, bf, fp, "BF16 rapido calibrado"};
  return {Path::FP32, bf, fp, "BF16 presente mas lento calibrado -> FP32"};
}


static Path calibrated_path(){ static Path p=resolve_dispatch_calibrado().path; return p; }

// ================= Otimizacao treino: packs transpostos, LN/attn bwd =================
// packA transposto vetorizado via gather: A logico = X^T (M=feat, K=tokens)
// ap[panel][r][kk] = par (X[2kk][i], X[2kk+1][i]), i=panel*MR+r
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void packA_bf16_tA_vec(const float* x, uint32_t* ap, int M, int K, int stride) {
  int mp = (M + MR - 1) / MR, K2 = (K + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < mp; p++) {
    for (int r = 0; r < MR; r++) {
      int i = p * MR + r;
      uint32_t* dst = ap + ((size_t)p * MR + r) * K2;
      if (i >= M) { memset(dst, 0, K2 * 4); continue; }
      for (int kk = 0; kk < K2; kk += 16) {
        int cnt = min(16, K2 - kk);
        alignas(64) int idx[16];
        for (int j = 0; j < 16; j++) {
          int t = 2 * (kk + j);
          idx[j] = (j < cnt && t < K) ? t * stride + i : i;
        }
        __m512i iv = _mm512_load_si512(idx);
        __m512 lo = _mm512_i32gather_ps(iv, x, 4);
        __m512i iv2 = _mm512_add_epi32(iv, _mm512_set1_epi32(stride));
        __m512 hi = _mm512_i32gather_ps(iv2, x, 4);
        // mascara bordas: kk>=cnt ou token impar inexistente -> 0
        alignas(64) float tmp[16];
        _mm512_store_ps(tmp, hi);
        for (int j = 0; j < 16; j++) if (j >= cnt || 2*(kk+j)+1 >= K) tmp[j] = 0;
        hi = _mm512_load_ps(tmp);
        _mm512_store_ps(tmp, lo);
        for (int j = 0; j < 16; j++) if (j >= cnt) tmp[j] = 0;
        lo = _mm512_load_ps(tmp);
        __m512i pair = _mm512_or_si512(
            _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(lo)),
            _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(hi)), 16));
        if (cnt == 16) _mm512_storeu_si512(dst + kk, pair);
        else { alignas(64) uint32_t t2[16]; _mm512_store_si512(t2, pair); memcpy(dst+kk, t2, cnt*4); }
      }
    }
  }
}

// packA transposto TILED (autotuning 2026-12-20, KB=16 otimo no sweep):
// bloco de KB pares de tokens fora, r dentro -> linhas reutilizadas em
// cache pelos MR feats do painel. Bytes IDENTICOS a packA_bf16_tA_vec
// (verificado memcmp no autotune e no gradcheck do treino).
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void packA_tA_tiled(const float* x, uint32_t* ap, int M, int K, int stride, int KB=16) {
  int mp = (M + MR - 1) / MR, K2 = (K + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < mp; p++) {
    for (int kk0 = 0; kk0 < K2; kk0 += KB) {
      int kend = min(K2, kk0 + KB);
      for (int r = 0; r < MR; r++) {
        int i = p * MR + r;
        uint32_t* dst = ap + ((size_t)p * MR + r) * K2;
        if (i >= M) { if (kk0 == 0) memset(dst, 0, K2 * 4); continue; }
        for (int kk = kk0; kk < kend; kk += 16) {
          int cnt = min(16, kend - kk);
          alignas(64) int idx[16];
          for (int j = 0; j < 16; j++) {
            int t = 2 * (kk + j);
            idx[j] = (j < cnt && t < K) ? t * stride + i : i;
          }
          __m512i iv = _mm512_load_si512(idx);
          __m512 lo = _mm512_i32gather_ps(iv, x, 4);
          __m512 hi = _mm512_i32gather_ps(_mm512_add_epi32(iv, _mm512_set1_epi32(stride)), x, 4);
          if (cnt < 16 || 2*(kk+15)+1 >= K) {
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, hi);
            for (int j = 0; j < 16; j++) if (j >= cnt || 2*(kk+j)+1 >= K) tmp[j] = 0;
            hi = _mm512_load_ps(tmp);
            _mm512_store_ps(tmp, lo);
            for (int j = 0; j < 16; j++) if (j >= cnt) tmp[j] = 0;
            lo = _mm512_load_ps(tmp);
          }
          __m512i pair = _mm512_or_si512(
              _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(lo)),
              _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(hi)), 16));
          if (cnt == 16) _mm512_storeu_si512(dst + kk, pair);
          else { alignas(64) uint32_t t2[16]; _mm512_store_si512(t2, pair); memcpy(dst+kk, t2, cnt*4); }
        }
      }
    }
  }
}
// transposicao bloqueada FP32 [R][C] -> [C][R] (swap de orientacao dW)
static void transpose_blocked(const float* a, float* b, int R, int C) {
  const int B = 32;
  #pragma omp parallel for schedule(static) collapse(2)
  for (int i0 = 0; i0 < R; i0 += B)
    for (int j0 = 0; j0 < C; j0 += B)
      for (int i = i0; i < min(R, i0+B); i++)
        for (int j = j0; j < min(C, j0+B); j++) b[(size_t)j*R+i] = a[(size_t)i*C+j];
}

// packB transposto vetorizado via gather: B logico = W^T, W armazenado [N][K]
// bp[panel][kk][jj] = par (W[j][2kk], W[j][2kk+1]), j=panel*NR+jj
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void packB_bf16_tB_vec(const float* w, uint32_t* bp, int K, int N) {
  int np = (N + NR - 1) / NR, K2 = (K + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < np; p++) {
    uint32_t* dst = bp + (size_t)p * K2 * NR;
    for (int kk = 0; kk < K2; kk++) {
      for (int half = 0; half < 2; half++) {
        int j0 = p * NR + half * 16;
        alignas(64) int idx[16];
        for (int j = 0; j < 16; j++) {
          int jj = j0 + j;
          idx[j] = (jj < N ? jj : 0) * K + 2 * kk;
        }
        __m512i iv = _mm512_load_si512(idx);
        __m512 lo = _mm512_i32gather_ps(iv, w, 4);
        __m512 hi = (2*kk+1 < K)
            ? _mm512_i32gather_ps(_mm512_add_epi32(iv, _mm512_set1_epi32(1)), w, 4)
            : _mm512_setzero_ps();
        alignas(64) float tmp[16];
        _mm512_store_ps(tmp, lo);
        for (int j = 0; j < 16; j++) if (j0 + j >= N) tmp[j] = 0;
        lo = _mm512_load_ps(tmp);
        _mm512_store_ps(tmp, hi);
        for (int j = 0; j < 16; j++) if (j0 + j >= N) tmp[j] = 0;
        hi = _mm512_load_ps(tmp);
        __m512i pair = _mm512_or_si512(
            _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(lo)),
            _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(hi)), 16));
        _mm512_storeu_si512(dst + (size_t)kk * NR + half * 16, pair);
      }
    }
  }
}
// GEMM BF16 com A e/ou B pre-empacotados (ap/bp no layout packA/packB)
static void gemm_bf16_pre(const float* a, const float* b, float* c,
                          int M, int N, int K, bool tA, bool tB,
                          const uint32_t* ap_pre, const uint32_t* bp_pre) {
  int mp = (M + MR - 1) / MR, np = (N + NR - 1) / NR, K2 = (K + 1) / 2;
  vector<uint32_t> ap, bp;
  const uint32_t* app = ap_pre; const uint32_t* bpp = bp_pre;
  if (!app) {
    ap.resize((size_t)mp * K2 * MR);
    if (tA && detect_cpu().bf16) packA_bf16_tA_vec(a, ap.data(), M, K, M);
    else packA_bf16(a, ap.data(), M, K, tA);
    app = ap.data();
  }
  if (!bpp) {
    bp.resize((size_t)np * K2 * NR);
    if (tB && detect_cpu().bf16) packB_bf16_tB_vec(b, bp.data(), K, N);
    else packB_bf16(b, bp.data(), K, N, tB);
    bpp = bp.data();
  }
  #pragma omp parallel for schedule(static) collapse(2)
  for (int pi = 0; pi < mp; pi++)
    for (int pj = 0; pj < np; pj++)
      bf16_tile(app + (size_t)pi * K2 * MR, bpp + (size_t)pj * K2 * NR,
                c, M, N, K2, pi * MR, pj * NR);
}
// API treino: usa packs transpostos vetorizados; ap/bp pre opcionais (BF16).
// Fallback FP32/scalar ignora prepacks (recalcula) — correto, mais lento.
static void forja_gemm2(const float* a, const float* b, float* c,
                        int M, int N, int K, bool tA = false, bool tB = false,
                        const uint32_t* ap_pre = nullptr,
                        const uint32_t* bp_pre = nullptr) {
  static Path p = calibrated_path();
  if (p == Path::BF16) gemm_bf16_pre(a, b, c, M, N, K, tA, tB, ap_pre, bp_pre);
  else if (p == Path::FP32) gemm_fp32(a, b, c, M, N, K, tA, tB);
  else gemm_scalar(a, b, c, M, N, K, tA, tB);
}

// bp_t do peso: B logico W^T [Nout][Kin], W armazenado [Kin][Nout].
// bp_t[panel Kin][kk Nout/2][jj] = par (W[j][2kk], W[j][2kk+1]) via gather
// sobre j (stride Nout). Vetorizado; substitui pack escalar transposto.
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void packB_peso_transposto(const float* w, uint32_t* bp, int Kin, int Nout) {
  int np = (Kin + NR - 1) / NR, K2 = (Nout + 1) / 2;
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < np; p++) {
    uint32_t* dst = bp + (size_t)p * K2 * NR;
    for (int kk = 0; kk < K2; kk++) {
      for (int half = 0; half < 2; half++) {
        int j0 = p * NR + half * 16;
        alignas(64) int idx[16];
        for (int j = 0; j < 16; j++) {
          int jj = j0 + j;
          idx[j] = (jj < Kin ? jj : 0) * Nout + 2 * kk;
        }
        __m512i iv = _mm512_load_si512(idx);
        __m512 lo = _mm512_i32gather_ps(iv, w, 4);
        __m512 hi = (2*kk+1 < Nout)
            ? _mm512_i32gather_ps(_mm512_add_epi32(iv, _mm512_set1_epi32(1)), w, 4)
            : _mm512_setzero_ps();
        alignas(64) float tmp[16];
        _mm512_store_ps(tmp, lo);
        for (int j = 0; j < 16; j++) if (j0 + j >= Kin) tmp[j] = 0;
        lo = _mm512_load_ps(tmp);
        _mm512_store_ps(tmp, hi);
        for (int j = 0; j < 16; j++) if (j0 + j >= Kin) tmp[j] = 0;
        hi = _mm512_load_ps(tmp);
        __m512i pair = _mm512_or_si512(
            _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(lo)),
            _mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(hi)), 16));
        _mm512_storeu_si512(dst + (size_t)kk * NR + half * 16, pair);
      }
    }
  }
}
// Pre-empacota peso W [Kin][Nout] p/ forward (bp) e W^T p/ dX (bp_t).
// Refrescar 1x/passo apos AdamW; reutilizado fwd+bwd sem repack escalar.
struct PesoPack {
  vector<uint32_t> bp, bp_t;
  void refresh(const float* w, int Kin, int Nout) {
    if (calibrated_path() != Path::BF16) { bp.clear(); bp_t.clear(); return; }
    int np = (Nout + NR - 1) / NR, K2 = (Kin + 1) / 2;
    bp.resize((size_t)np * K2 * NR);
    packB_bf16(w, bp.data(), Kin, Nout, false);
    int np_t = (Kin + NR - 1) / NR, K2_t = (Nout + 1) / 2;
    bp_t.resize((size_t)np_t * K2_t * NR);
    packB_peso_transposto(w, bp_t.data(), Kin, Nout);
  }
  const uint32_t* fwd() const { return bp.empty() ? nullptr : bp.data(); }
  const uint32_t* bwd() const { return bp_t.empty() ? nullptr : bp_t.data(); }
};

// LN forward com stats guardadas (mean/rstd por linha) p/ backward fundido
__attribute__((target("avx512f,avx512bw,avx512bf16,fma")))
static void fused_add_ln_384_stats_vec(const float* x, const float* r, float* res_out,
                                   float* y, uint32_t* ybf,
                                   const float* gamma, const float* beta,
                                   float* mean_out, float* rstd_out,
                                   int M, float eps) {
  const int D = 384, NV = 24;
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* xr = x + (size_t)i * D;
    const float* rr = r + (size_t)i * D;
    __m512 v[24];
    __m512 s = _mm512_setzero_ps(), sq = _mm512_setzero_ps();
    for (int k = 0; k < NV; k++) {
      v[k] = _mm512_add_ps(_mm512_loadu_ps(xr + 16*k), _mm512_loadu_ps(rr + 16*k));
      s = _mm512_add_ps(s, v[k]); sq = _mm512_fmadd_ps(v[k], v[k], sq);
    }
    float mean = hsum_ps(s) / D;
    float var = hsum_ps(sq) / D - mean * mean;
    float inv = 1.0f / sqrtf(var + eps);
    if (mean_out) { mean_out[i] = mean; rstd_out[i] = inv; }
    __m512 mv = _mm512_set1_ps(mean), iv = _mm512_set1_ps(inv);
    float* ro = res_out + (size_t)i * D;
    float* yo = y + (size_t)i * D;
    for (int k = 0; k < NV; k++) {
      _mm512_storeu_ps(ro + 16*k, v[k]);
      __m512 n = _mm512_mul_ps(_mm512_sub_ps(v[k], mv), iv);
      __m512 out = _mm512_fmadd_ps(n, _mm512_loadu_ps(gamma + 16*k),
                                   _mm512_loadu_ps(beta + 16*k));
      if (y) _mm512_storeu_ps(yo + 16*k, out);
      if (ybf) {
        uint32_t* dst = ybf + ((size_t)(i / MR) * MR + (i % MR)) * (D / 2);
        _mm256_storeu_si256((__m256i*)(dst + 8*k), (__m256i)_mm512_cvtneps_pbh(out));
      }
    }
  }
}
// LN stats sem BF16: AVX-512F (sem pack) e escalar (pior maquina).
__attribute__((target("avx512f,fma")))
static void fused_add_ln_384_stats_f32(const float* x, const float* r, float* res_out,
                                   float* y, const float* gamma, const float* beta,
                                   float* mean_out, float* rstd_out,
                                   int M, float eps) {
  const int D = 384, NV = 24;
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* xr = x + (size_t)i * D;
    const float* rr = r + (size_t)i * D;
    __m512 v[24];
    __m512 s = _mm512_setzero_ps(), sq = _mm512_setzero_ps();
    for (int k = 0; k < NV; k++) {
      v[k] = _mm512_add_ps(_mm512_loadu_ps(xr + 16*k), _mm512_loadu_ps(rr + 16*k));
      s = _mm512_add_ps(s, v[k]); sq = _mm512_fmadd_ps(v[k], v[k], sq);
    }
    float mean = hsum_ps(s) / D;
    float var = hsum_ps(sq) / D - mean * mean;
    float inv = 1.0f / sqrtf(var + eps);
    if (mean_out) { mean_out[i] = mean; rstd_out[i] = inv; }
    __m512 mv = _mm512_set1_ps(mean), iv = _mm512_set1_ps(inv);
    float* ro = res_out + (size_t)i * D;
    float* yo = y + (size_t)i * D;
    for (int k = 0; k < NV; k++) {
      _mm512_storeu_ps(ro + 16*k, v[k]);
      __m512 n = _mm512_mul_ps(_mm512_sub_ps(v[k], mv), iv);
      __m512 out = _mm512_fmadd_ps(n, _mm512_loadu_ps(gamma + 16*k),
                                   _mm512_loadu_ps(beta + 16*k));
      if (y) _mm512_storeu_ps(yo + 16*k, out);
    }
  }
}
static void fused_add_ln_384_stats_scalar(const float* x, const float* r, float* res_out,
                                   float* y, uint32_t* ybf,
                                   const float* gamma, const float* beta,
                                   float* mean_out, float* rstd_out,
                                   int M, float eps) {
  const int D = 384;
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++) {
    const float* xr = x + (size_t)i * D;
    const float* rr = r + (size_t)i * D;
    float* ro = res_out + (size_t)i * D;
    double s = 0, sq = 0;
    for (int k = 0; k < D; k++) {
      ro[k] = xr[k] + rr[k];
      s += ro[k]; sq += (double)ro[k] * ro[k];
    }
    double mean = s / D;
    double var = sq / D - mean * mean;
    float inv = (float)(1.0 / sqrt(var + eps));
    if (mean_out) { mean_out[i] = (float)mean; rstd_out[i] = inv; }
    if (y) {
      float* yo = y + (size_t)i * D;
      for (int k = 0; k < D; k++)
        yo[k] = (float)((ro[k] - mean) * inv) * gamma[k] + beta[k];
      if (ybf) {
        uint32_t* dst = ybf + ((size_t)(i / MR) * MR + (i % MR)) * (D / 2);
        for (int kk = 0; kk < D / 2; kk++)
          dst[kk] = (uint32_t)f2bf(yo[2*kk]) | ((uint32_t)f2bf(yo[2*kk+1]) << 16);
      }
    }
  }
}
static void fused_add_ln_384_stats(const float* x, const float* r, float* res_out,
                                   float* y, uint32_t* ybf,
                                   const float* gamma, const float* beta,
                                   float* mean_out, float* rstd_out,
                                   int M, float eps) {
  if (calibrated_path() == Path::SCALAR)
    fused_add_ln_384_stats_scalar(x, r, res_out, y, ybf, gamma, beta, mean_out, rstd_out, M, eps);
  else if (cpu_bf16_caps())
    fused_add_ln_384_stats_vec(x, r, res_out, y, ybf, gamma, beta, mean_out, rstd_out, M, eps);
  else
    fused_add_ln_384_stats_f32(x, r, res_out, y, gamma, beta, mean_out, rstd_out, M, eps);
}
// LN backward fundido (de forja-backward): dx + dgamma/dbeta (atribuidos)
__attribute__((target("avx512f,fma")))
static void ln_bwd_fused_384_vec(const float* res, const float* dy,
                             const float* gamma, const float* mean,
                             const float* rstd, float* dx,
                             float* dgamma, float* dbeta, int M) {
  const int D = 384, NV = 24;
  int NT = omp_get_max_threads();
  vector<float> part((size_t)NT * 2 * D, 0.0f);
  #pragma omp parallel
  {
    int tid = omp_get_thread_num();
    float* pg = part.data() + (size_t)tid * 2 * D;
    float* pb = pg + D;
    #pragma omp for schedule(static)
    for (int i = 0; i < M; i++) {
      const float* rr = res + (size_t)i * D;
      const float* dr = dy + (size_t)i * D;
      __m512 mv = _mm512_set1_ps(mean[i]), rv = _mm512_set1_ps(rstd[i]);
      __m512 sg = _mm512_setzero_ps(), sgx = _mm512_setzero_ps();
      for (int k = 0; k < NV; k++) {
        __m512 xh = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(rr + 16*k), mv), rv);
        __m512 d = _mm512_loadu_ps(dr + 16*k);
        __m512 g = _mm512_mul_ps(d, _mm512_loadu_ps(gamma + 16*k));
        sg = _mm512_add_ps(sg, g); sgx = _mm512_fmadd_ps(g, xh, sgx);
        _mm512_storeu_ps(pg + 16*k, _mm512_fmadd_ps(d, xh, _mm512_loadu_ps(pg + 16*k)));
        _mm512_storeu_ps(pb + 16*k, _mm512_add_ps(d, _mm512_loadu_ps(pb + 16*k)));
      }
      __m512 mg = _mm512_set1_ps(hsum_ps(sg) / D);
      __m512 mgx = _mm512_set1_ps(hsum_ps(sgx) / D);
      float* dxr = dx + (size_t)i * D;
      for (int k = 0; k < NV; k++) {
        __m512 xh = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(rr + 16*k), mv), rv);
        __m512 g = _mm512_mul_ps(_mm512_loadu_ps(dr + 16*k),
                                 _mm512_loadu_ps(gamma + 16*k));
        __m512 v = _mm512_sub_ps(_mm512_sub_ps(g, mg), _mm512_mul_ps(xh, mgx));
        _mm512_storeu_ps(dxr + 16*k, _mm512_mul_ps(v, rv));
      }
    }
  }
  for (int k = 0; k < D; k++) {
    float sg = 0, sb = 0;
    for (int t = 0; t < NT; t++) {
      sg += part[(size_t)t * 2 * D + k];
      sb += part[(size_t)t * 2 * D + D + k];
    }
    dgamma[k] = sg; dbeta[k] = sb;
  }
}

static void ln_bwd_fused_384_scalar(const float* res, const float* dy,
                             const float* gamma, const float* mean,
                             const float* rstd, float* dx,
                             float* dgamma, float* dbeta, int M) {
  const int D = 384;
  // 1 thread no pior caso; com OpenMP cada thread acumula parcial proprio
  int NT = omp_get_max_threads();
  vector<double> part((size_t)NT * 2 * D, 0.0);
  #pragma omp parallel
  {
    int tid = omp_get_thread_num();
    double* pg = part.data() + (size_t)tid * 2 * D;
    double* pb = pg + D;
    #pragma omp for schedule(static)
    for (int i = 0; i < M; i++) {
      const float* rr = res + (size_t)i * D;
      const float* dr = dy + (size_t)i * D;
      double sg = 0, sgx = 0;
      for (int k = 0; k < D; k++) {
        double xh = (rr[k] - mean[i]) * rstd[i];
        double g = (double)dr[k] * gamma[k];
        sg += g; sgx += g * xh;
        pg[k] += dr[k] * xh; pb[k] += dr[k];
      }
      double mg = sg / D, mgx = sgx / D;
      float* dxr = dx + (size_t)i * D;
      for (int k = 0; k < D; k++) {
        double xh = (rr[k] - mean[i]) * rstd[i];
        double g = (double)dr[k] * gamma[k];
        dxr[k] = (float)((g - mg - xh * mgx) * rstd[i]);
      }
    }
  }
  for (int k = 0; k < D; k++) {
    double sg = 0, sb = 0;
    for (int t = 0; t < NT; t++) {
      sg += part[(size_t)t * 2 * D + k];
      sb += part[(size_t)t * 2 * D + D + k];
    }
    dgamma[k] = (float)sg; dbeta[k] = (float)sb;
  }
}
static void ln_bwd_fused_384(const float* res, const float* dy,
                             const float* gamma, const float* mean,
                             const float* rstd, float* dx,
                             float* dgamma, float* dbeta, int M) {
  if (calibrated_path() == Path::SCALAR)
    ln_bwd_fused_384_scalar(res, dy, gamma, mean, rstd, dx, dgamma, dbeta, M);
  else
    ln_bwd_fused_384_vec(res, dy, gamma, mean, rstd, dx, dgamma, dbeta, M);
}

// Atencao com layout generico: base(b,h)=ptr + b*bstride + h*hstride,
// linha t em base + t*srow. QKV fundido: bstride=T*3D hstride=DH srow=3D,
// Q/K/V offsets 0/D/2D no mesmo buffer. Separado: bstride=H*T*dh etc.
struct AttnLayout {
  int B, H, T, dh;
  int bstride_qkv, hstride_qkv, srow_qkv, off_q, off_k, off_v;
  int bstride_o, hstride_o, srow_o;
};
__attribute__((target("avx512f,fma")))
static void attn_fwd_layout_vec(const float* qkv, float* O, float* L,
                            const AttnLayout& a) {
  const float scale = 1.0f / sqrtf((float)a.dh);
  #pragma omp parallel for schedule(static) collapse(2)
  for (int b = 0; b < a.B; b++) for (int h = 0; h < a.H; h++) {
    const float* Qh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_q;
    const float* Kh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_k;
    const float* Vh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_v;
    float* Oh = O + (size_t)b*a.bstride_o + (size_t)h*a.hstride_o;
    float* Lh = L ? L + ((size_t)b*a.H + h) * a.T : nullptr;
    alignas(64) float KT[64 * 128];
    for (int j = 0; j < a.T; j++)
      for (int k = 0; k < a.dh; k++)
        KT[(size_t)k * a.T + j] = Kh[(size_t)j * a.srow_qkv + k];
    for (int q0 = 0; q0 < a.T; q0 += 4) {
      __m512 out[4][4];
      for (int r = 0; r < 4; r++) for (int d = 0; d < 4; d++) out[r][d] = _mm512_setzero_ps();
      float m[4] = {-1e30f,-1e30f,-1e30f,-1e30f}, l[4] = {0,0,0,0};
      for (int j0 = 0; j0 < a.T; j0 += 16) {
        __m512 sc[4];
        for (int r = 0; r < 4; r++) sc[r] = _mm512_setzero_ps();
        for (int k = 0; k < a.dh; k++) {
          __m512 kv = _mm512_loadu_ps(KT + (size_t)k * a.T + j0);
          for (int r = 0; r < 4; r++)
            sc[r] = _mm512_fmadd_ps(_mm512_set1_ps(Qh[(size_t)(q0+r)*a.srow_qkv + k]), kv, sc[r]);
        }
        alignas(64) float P[4][16];
        for (int r = 0; r < 4; r++) {
          sc[r] = _mm512_mul_ps(sc[r], _mm512_set1_ps(scale));
          if (j0 + 15 > q0 + r) {
            alignas(64) float tmp[16]; _mm512_store_ps(tmp, sc[r]);
            for (int j = 0; j < 16; j++) if (j0 + j > q0 + r) tmp[j] = -1e30f;
            sc[r] = _mm512_load_ps(tmp);
          }
          float mnew = max(m[r], hmax_ps(sc[r]));
          float alpha = expf(m[r] - mnew);
          for (int d = 0; d < 4; d++) out[r][d] = _mm512_mul_ps(out[r][d], _mm512_set1_ps(alpha));
          __m512 p = exp_ps(_mm512_sub_ps(sc[r], _mm512_set1_ps(mnew)));
          _mm512_store_ps(P[r], p);
          l[r] = l[r] * alpha + hsum_ps(p);
          m[r] = mnew;
        }
        for (int j = 0; j < 16; j++) {
          const float* vrow = Vh + (size_t)(j0 + j) * a.srow_qkv;
          __m512 vv[4];
          for (int d = 0; d < 4; d++) vv[d] = _mm512_loadu_ps(vrow + 16*d);
          for (int r = 0; r < 4; r++) {
            __m512 pv = _mm512_set1_ps(P[r][j]);
            for (int d = 0; d < 4; d++) out[r][d] = _mm512_fmadd_ps(pv, vv[d], out[r][d]);
          }
        }
      }
      for (int r = 0; r < 4; r++) {
        __m512 iv = _mm512_set1_ps(1.0f / l[r]);
        for (int d = 0; d < 4; d++)
          _mm512_storeu_ps(Oh + (size_t)(q0+r)*a.srow_o + 16*d, _mm512_mul_ps(out[r][d], iv));
        if (Lh) Lh[q0+r] = m[r] + logf(l[r]);
      }
    }
  }
}
// Atencao backward Flash (de forja-backward) com layout generico.
// dO layout = O; dqkv layout = qkv (escreve dQ/dK/dV nos offsets).
__attribute__((target("avx512f,fma")))
static void attn_bwd_layout_vec(const float* qkv, const float* O, const float* dO,
                            const float* L, float* dqkv, const AttnLayout& a) {
  const float scale = 1.0f / sqrtf((float)a.dh);
  #pragma omp parallel for schedule(static) collapse(2)
  for (int b = 0; b < a.B; b++) for (int h = 0; h < a.H; h++) {
    const float* Qh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_q;
    const float* Kh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_k;
    const float* Vh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_v;
    const float* Oh = O + (size_t)b*a.bstride_o + (size_t)h*a.hstride_o;
    const float* dOh = dO + (size_t)b*a.bstride_o + (size_t)h*a.hstride_o;
    const float* Lh = L + ((size_t)b*a.H + h) * a.T;
    float* dQh = dqkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_q;
    float* dKh = dqkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_k;
    float* dVh = dqkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_v;
    for (int j = 0; j < a.T; j++) {
      memset(dKh + (size_t)j*a.srow_qkv, 0, a.dh*4);
      memset(dVh + (size_t)j*a.srow_qkv, 0, a.dh*4);
    }
    alignas(64) float KT[64*128], VT[64*128], Dd[128];
    for (int j = 0; j < a.T; j++)
      for (int k = 0; k < a.dh; k++) {
        KT[(size_t)k*a.T+j] = Kh[(size_t)j*a.srow_qkv+k];
        VT[(size_t)k*a.T+j] = Vh[(size_t)j*a.srow_qkv+k];
      }
    for (int i = 0; i < a.T; i++) {
      __m512 s = _mm512_setzero_ps();
      for (int d = 0; d < a.dh; d += 16)
        s = _mm512_fmadd_ps(_mm512_loadu_ps(dOh+(size_t)i*a.srow_o+d),
                            _mm512_loadu_ps(Oh+(size_t)i*a.srow_o+d), s);
      Dd[i] = hsum_ps(s);
    }
    for (int q0 = 0; q0 < a.T; q0 += 4) {
      __m512 dq[4][4];
      for (int r = 0; r < 4; r++) for (int d = 0; d < 4; d++) dq[r][d] = _mm512_setzero_ps();
      for (int j0 = 0; j0 <= q0 + 3; j0 += 16) {
        alignas(64) float P[4][16], dS[4][16];
        for (int r = 0; r < 4; r++) {
          __m512 sc = _mm512_setzero_ps();
          for (int k = 0; k < a.dh; k++)
            sc = _mm512_fmadd_ps(_mm512_set1_ps(Qh[(size_t)(q0+r)*a.srow_qkv+k]),
                                 _mm512_loadu_ps(KT+(size_t)k*a.T+j0), sc);
          sc = _mm512_mul_ps(sc, _mm512_set1_ps(scale));
          __m512 p = exp_ps(_mm512_sub_ps(sc, _mm512_set1_ps(Lh[q0+r])));
          if (j0 + 15 > q0 + r) {
            alignas(64) float tmp[16]; _mm512_store_ps(tmp, p);
            for (int j = 0; j < 16; j++) if (j0+j > q0+r) tmp[j] = 0.0f;
            p = _mm512_load_ps(tmp);
          }
          _mm512_store_ps(P[r], p);
        }
        for (int r = 0; r < 4; r++) {
          __m512 dp = _mm512_setzero_ps();
          for (int d = 0; d < a.dh; d++)
            dp = _mm512_fmadd_ps(_mm512_set1_ps(dOh[(size_t)(q0+r)*a.srow_o+d]),
                                 _mm512_loadu_ps(VT+(size_t)d*a.T+j0), dp);
          __m512 ds = _mm512_mul_ps(_mm512_load_ps(P[r]),
            _mm512_mul_ps(_mm512_sub_ps(dp, _mm512_set1_ps(Dd[q0+r])),
                          _mm512_set1_ps(scale)));
          _mm512_store_ps(dS[r], ds);
        }
        for (int j = 0; j < 16; j++) {
          const float* krow = Kh + (size_t)(j0+j)*a.srow_qkv;
          __m512 kv[4];
          for (int d = 0; d < 4; d++) kv[d] = _mm512_loadu_ps(krow+16*d);
          for (int r = 0; r < 4; r++) {
            __m512 ds = _mm512_set1_ps(dS[r][j]);
            for (int d = 0; d < 4; d++) dq[r][d] = _mm512_fmadd_ps(ds, kv[d], dq[r][d]);
          }
          float* dvrow = dVh + (size_t)(j0+j)*a.srow_qkv;
          float* dkrow = dKh + (size_t)(j0+j)*a.srow_qkv;
          __m512 dv[4], dk[4];
          for (int d = 0; d < 4; d++) {
            dv[d] = _mm512_loadu_ps(dvrow+16*d);
            dk[d] = _mm512_loadu_ps(dkrow+16*d);
          }
          for (int r = 0; r < 4; r++) {
            __m512 pv = _mm512_set1_ps(P[r][j]);
            __m512 ds = _mm512_set1_ps(dS[r][j]);
            const float* dor = dOh + (size_t)(q0+r)*a.srow_o;
            const float* qr = Qh + (size_t)(q0+r)*a.srow_qkv;
            for (int d = 0; d < 4; d++) {
              dv[d] = _mm512_fmadd_ps(pv, _mm512_loadu_ps(dor+16*d), dv[d]);
              dk[d] = _mm512_fmadd_ps(ds, _mm512_loadu_ps(qr+16*d), dk[d]);
            }
          }
          for (int d = 0; d < 4; d++) {
            _mm512_storeu_ps(dvrow+16*d, dv[d]);
            _mm512_storeu_ps(dkrow+16*d, dk[d]);
          }
        }
      }
      for (int r = 0; r < 4; r++)
        for (int d = 0; d < 4; d++)
          _mm512_storeu_ps(dQh+(size_t)(q0+r)*a.srow_qkv+16*d, dq[r][d]);
    }
  }
}

// Atencao escalar (pior maquina): softmax causal direto, L=logsumexp
// guardado p/ backward recomputar P sem materializar matriz T x T.
static void attn_fwd_layout_scalar(const float* qkv, float* O, float* L,
                                   const AttnLayout& a) {
  const float scale = 1.0f / sqrtf((float)a.dh);
  #pragma omp parallel for schedule(static) collapse(2)
  for (int b = 0; b < a.B; b++) for (int h = 0; h < a.H; h++) {
    const float* Qh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_q;
    const float* Kh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_k;
    const float* Vh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_v;
    float* Oh = O + (size_t)b*a.bstride_o + (size_t)h*a.hstride_o;
    float* Lh = L ? L + ((size_t)b*a.H + h) * a.T : nullptr;
    vector<float> sc(a.T);
    for (int i = 0; i < a.T; i++) {
      const float* q = Qh + (size_t)i * a.srow_qkv;
      float m = -1e30f;
      for (int j = 0; j <= i; j++) {
        const float* krow = Kh + (size_t)j * a.srow_qkv;
        float s = 0;
        for (int d = 0; d < a.dh; d++) s += q[d] * krow[d];
        sc[j] = s * scale;
        if (sc[j] > m) m = sc[j];
      }
      float l = 0;
      for (int j = 0; j <= i; j++) { sc[j] = expf(sc[j] - m); l += sc[j]; }
      float* o = Oh + (size_t)i * a.srow_o;
      for (int d = 0; d < a.dh; d++) o[d] = 0;
      for (int j = 0; j <= i; j++) {
        const float* vrow = Vh + (size_t)j * a.srow_qkv;
        float p = sc[j];
        for (int d = 0; d < a.dh; d++) o[d] += p * vrow[d];
      }
      float inv = 1.0f / l;
      for (int d = 0; d < a.dh; d++) o[d] *= inv;
      if (Lh) Lh[i] = m + logf(l);
    }
  }
}
static void attn_bwd_layout_scalar(const float* qkv, const float* O, const float* dO,
                                   const float* L, float* dqkv, const AttnLayout& a) {
  const float scale = 1.0f / sqrtf((float)a.dh);
  #pragma omp parallel for schedule(static) collapse(2)
  for (int b = 0; b < a.B; b++) for (int h = 0; h < a.H; h++) {
    const float* Qh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_q;
    const float* Kh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_k;
    const float* Vh = qkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_v;
    const float* Oh = O + (size_t)b*a.bstride_o + (size_t)h*a.hstride_o;
    const float* dOh = dO + (size_t)b*a.bstride_o + (size_t)h*a.hstride_o;
    const float* Lh = L + ((size_t)b*a.H + h) * a.T;
    float* dQh = dqkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_q;
    float* dKh = dqkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_k;
    float* dVh = dqkv + (size_t)b*a.bstride_qkv + (size_t)h*a.hstride_qkv + a.off_v;
    for (int j = 0; j < a.T; j++) {
      memset(dQh + (size_t)j*a.srow_qkv, 0, a.dh*4);
      memset(dKh + (size_t)j*a.srow_qkv, 0, a.dh*4);
      memset(dVh + (size_t)j*a.srow_qkv, 0, a.dh*4);
    }
    for (int i = 0; i < a.T; i++) {
      const float* q = Qh + (size_t)i * a.srow_qkv;
      const float* o = Oh + (size_t)i * a.srow_o;
      const float* dor = dOh + (size_t)i * a.srow_o;
      float* dq = dQh + (size_t)i * a.srow_qkv;
      float Dd = 0;
      for (int d = 0; d < a.dh; d++) Dd += dor[d] * o[d];
      for (int j = 0; j <= i; j++) {
        const float* krow = Kh + (size_t)j * a.srow_qkv;
        const float* vrow = Vh + (size_t)j * a.srow_qkv;
        float s = 0, dp = 0;
        for (int d = 0; d < a.dh; d++) { s += q[d] * krow[d]; dp += dor[d] * vrow[d]; }
        float p = expf(s * scale - Lh[i]);
        float ds = p * (dp - Dd) * scale;
        float* dk = dKh + (size_t)j * a.srow_qkv;
        float* dv = dVh + (size_t)j * a.srow_qkv;
        for (int d = 0; d < a.dh; d++) {
          dq[d] += ds * krow[d];
          dk[d] += ds * q[d];
          dv[d] += p * dor[d];
        }
      }
    }
  }
}
static void attn_fwd_layout(const float* qkv, float* O, float* L,
                            const AttnLayout& a) {
  if (calibrated_path() == Path::SCALAR) attn_fwd_layout_scalar(qkv, O, L, a);
  else attn_fwd_layout_vec(qkv, O, L, a);
}
static void attn_bwd_layout(const float* qkv, const float* O, const float* dO,
                            const float* L, float* dqkv, const AttnLayout& a) {
  if (calibrated_path() == Path::SCALAR) attn_bwd_layout_scalar(qkv, O, dO, L, dqkv, a);
  else attn_bwd_layout_vec(qkv, O, dO, L, dqkv, a);
}
