// FORJA v4 — GEMM generalizado para formas reais de Transformer + dispatch.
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

// ---------------- escalar (fallback final) ----------------
static void gemm_scalar(const float* a, const float* b, float* c,
                        int M, int N, int K, bool tA, bool tB) {
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      float s = 0;
      for (int k = 0; k < K; k++) s += a_at(a, i, k, M, K, tA) * b_at(b, k, j, K, N, tB);
      c[(size_t)i * N + j] = s;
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
  vector<float> bp;
  const float* bpp = bp_pre;
  if (!bpp) { bp.resize((size_t)np * K * NR); packB_fp32(b, bp.data(), K, N, tB); bpp = bp.data(); }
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
  vector<uint32_t> ap((size_t)mp * K2 * MR), bp;
  packA_bf16(a, ap.data(), M, K, tA);
  const uint32_t* bpp = bp_pre;
  if (!bpp) { bp.resize((size_t)np * K2 * NR); packB_bf16(b, bp.data(), K, N, tB); bpp = bp.data(); }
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
  vector<uint32_t> ap((size_t)batch * mp * K2 * MR), bp((size_t)batch * np * K2 * NR);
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

// ---------------- API com dispatch ----------------
static void forja_gemm(const float* a, const float* b, float* c,
                       int M, int N, int K, bool tA = false, bool tB = false) {
  static Path p = resolve_path();
  if (p == Path::BF16) gemm_bf16(a, b, c, M, N, K, tA, tB);
  else if (p == Path::FP32) gemm_fp32(a, b, c, M, N, K, tA, tB);
  else gemm_scalar(a, b, c, M, N, K, tA, tB);
}

// ---------------- bench ----------------
struct Shape { const char* name; int M, N, K; bool tA, tB; int batch; };
static double bench_best(function<void()> fn, int reps) {
  fn(); fn(); // warmup
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    auto t0 = chrono::high_resolution_clock::now();
    fn();
    auto t1 = chrono::high_resolution_clock::now();
    best = min(best, chrono::duration<double>(t1 - t0).count());
  }
  return best;
}
int main() {
  CpuFeat f = detect_cpu();
  Path p = resolve_path();
  printf("CPU: avx512f=%d bw=%d bf16=%d fma=%d oszmm=%d | dispatch=%s | threads=%d\n",
         f.avx512f, f.avx512bw, f.bf16, f.fma, f.oszmm,
         p == Path::BF16 ? "BF16" : p == Path::FP32 ? "FP32" : "SCALAR",
         omp_get_max_threads());
  mt19937 rng(42);

  // ---- correcao: bordas impares x transposicoes, todos os caminhos ----
  printf("\nCORRECAO (vs double, A~N(0,1) B~N(0,1/K)):\n");
  struct CS { int M, N, K; bool tA, tB; };
  for (auto s : vector<CS>{{37,29,53,false,false},{37,29,53,true,false},
                           {37,29,53,false,true},{37,29,53,true,true},
                           {1,1,1,false,false},{7,5,3,false,true},
                           {129,33,65,false,false},{128,128,64,false,true}}) {
    int M=s.M,N=s.N,K=s.K;
    normal_distribution<float> dA(0,1), dB(0, 1.0f/sqrt((float)K));
    vector<float> a((size_t)(s.tA?K*M:M*K)), b((size_t)(s.tB?N*K:K*N));
    for (auto& x:a) x=dA(rng); for (auto& x:b) x=dB(rng);
    vector<double> ref((size_t)M*N,0);
    for (int i=0;i<M;i++) for (int j=0;j<N;j++) {
      double sm=0; for (int k=0;k<K;k++) sm += (double)a_at(a.data(),i,k,M,K,s.tA)*b_at(b.data(),k,j,K,N,s.tB);
      ref[(size_t)i*N+j]=sm;
    }
    double ref_rms=0; for (double x:ref) ref_rms+=x*x; ref_rms=sqrt(ref_rms/ref.size());
    auto report=[&](const char* nm, vector<float>& c){
      double mx=0,se=0; for (size_t i=0;i<c.size();i++){double d=fabs(c[i]-ref[i]); mx=max(mx,d); se+=d*d;}
      printf("  %dx%dx%d tA=%d tB=%d %-7s max=%.2e rms_rel=%.4f%%\n",M,N,K,s.tA,s.tB,nm,mx,100*sqrt(se/c.size())/ref_rms);
    };
    vector<float> c((size_t)M*N);
    gemm_scalar(a.data(),b.data(),c.data(),M,N,K,s.tA,s.tB); report("scalar",c);
    if (f.avx512f && f.oszmm) { gemm_fp32(a.data(),b.data(),c.data(),M,N,K,s.tA,s.tB); report("fp32",c); }
    if (f.bf16 && f.oszmm)    { gemm_bf16(a.data(),b.data(),c.data(),M,N,K,s.tA,s.tB); report("bf16",c); }
  }

  // ---- formas reais: d=384, 6 cabecas x64, ctx=128, batch=8 => M=1024 ----
  vector<Shape> shapes = {
    {"fwd QKV      1024x384x1152", 1024,1152,384,false,false,1},
    {"fwd attn-out 1024x384x384 ", 1024,384,384,false,false,1},
    {"fwd MLP up   1024x384x1536", 1024,1536,384,false,false,1},
    {"fwd MLP down 1024x1536x384", 1024,384,1536,false,false,1},
    {"fwd logits   1024x384x256 ", 1024,256,384,false,false,1},
    {"bwd dX up    1024x1536x384t",1024,384,1536,false,true,1},
    {"bwd dW up    384x1024x1536t",384,1536,1024,true,false,1},
    {"bwd dW QKV   384x1024x1152t",384,1152,1024,true,false,1},
    {"attn scores  48x(128x64x128t)",128,128,64,false,true,48},
    {"attn PV      48x(128x128x64)",128,64,128,false,false,48},
  };
  printf("\nBENCH (melhor de N, packing incluido salvo 'B pre'):\n");
  printf("%-32s %10s %10s %10s %8s %8s  %s\n","forma","fp32 GF","bf16 GF","bf16pre GF","bf/fp","pre/fp","erro bf16 rms_rel");
  double sum_fp=0,sum_bf=0,sum_pre=0,sum_fl=0;
  for (auto& s : shapes) {
    int M=s.M,N=s.N,K=s.K,B=s.batch;
    normal_distribution<float> dA(0,1), dB(0, 1.0f/sqrt((float)K));
    vector<float> a((size_t)B*(s.tA?K*M:M*K)), b((size_t)B*(s.tB?N*K:K*N)), c((size_t)B*M*N);
    for (auto& x:a) x=dA(rng); for (auto& x:b) x=dB(rng);
    double flops = 2.0*B*M*N*K;
    int reps = flops > 5e8 ? 15 : 30;
    // referencia fp32 p/ erro (1a matriz do batch)
    vector<float> cref((size_t)M*N);
    gemm_fp32(a.data(),b.data(),cref.data(),M,N,K,s.tA,s.tB);
    double ref_rms=0; for (float x:cref) ref_rms+=(double)x*x; ref_rms=sqrt(ref_rms/cref.size());

    auto run_fp32=[&]{ for(int bt=0;bt<B;bt++)
      gemm_fp32(a.data()+bt*(s.tA?(size_t)K*M:(size_t)M*K), b.data()+bt*(s.tB?(size_t)N*K:(size_t)K*N),
                c.data()+bt*(size_t)M*N, M,N,K,s.tA,s.tB); };
    auto run_bf16=[&]{ if (B>1) gemm_bf16_batched(a.data(),b.data(),c.data(),B,M,N,K,s.tA,s.tB,
                        s.tA?(size_t)K*M:(size_t)M*K, s.tB?(size_t)N*K:(size_t)K*N, (size_t)M*N);
                       else gemm_bf16(a.data(),b.data(),c.data(),M,N,K,s.tA,s.tB); };
    double t_fp = bench_best(run_fp32, reps);
    double t_bf = bench_best(run_bf16, reps);
    // erro bf16 na 1a matriz
    run_bf16();
    double se=0; for (size_t i=0;i<cref.size();i++){double d=c[i]-cref[i]; se+=d*d;}
    double err_rel = 100*sqrt(se/cref.size())/ref_rms;
    // B pre-empacotado (so batch=1; peso reutilizado)
    double t_pre = -1;
    if (B==1) {
      int np=(N+NR-1)/NR, K2=(K+1)/2;
      vector<uint32_t> bp((size_t)np*K2*NR);
      packB_bf16(b.data(), bp.data(), K, N, s.tB);
      t_pre = bench_best([&]{ gemm_bf16(a.data(),b.data(),c.data(),M,N,K,s.tA,s.tB,bp.data()); }, reps);
    }
    printf("%-32s %10.1f %10.1f %10s %7.2fx %7s  %.3f%%\n", s.name,
           flops/t_fp/1e9, flops/t_bf/1e9,
           t_pre>0?to_string((int)llround(flops/t_pre/1e9)).c_str():"-",
           t_fp/t_bf, t_pre>0?(to_string(t_fp/t_pre).substr(0,4)+"x").c_str():"-", err_rel);
    sum_fp+=t_fp; sum_bf+=t_bf; sum_fl+=flops; if(t_pre>0) sum_pre+=t_pre; else sum_pre+=t_bf;
  }
  printf("%-32s %10.1f %10.1f %10.1f %7.2fx %6.2fx\n","TOTAL (soma das formas)",
         sum_fl/sum_fp/1e9, sum_fl/sum_bf/1e9, sum_fl/sum_pre/1e9, sum_fp/sum_bf, sum_fp/sum_pre);
  return 0;
}
