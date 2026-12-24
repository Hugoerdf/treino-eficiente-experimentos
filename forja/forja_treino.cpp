// FORJA treino otimizado (2026-12-20): passo completo fwd/bwd/AdamW.
// Otimizacoes vs prototipo inicial (mediana local 1,91s/passo L12):
//  1. Atencao backward Flash fundida (forja-backward), L guardado do fwd.
//  2. Ativacoes guardadas por camada (sem recomputo forward no backward).
//  3. LN backward fundido vetorizado (stats mean/rstd guardadas).
//  4. QKV sem split/merge: atencao le/escreve direto no buffer [M][3D].
//  5. Pesos pre-empacotados 1x/passo (fwd + transposto p/ dX);
//     packs transpostos vetorizados via gather (dW/dX).
//  6. LN/GELU forward emitem packA BF16 p/ GEMM seguinte (sem packA).
//  7. Clip fundido no AdamW; sem copias de buffers no backward.
//  8. Familia dW combinada (autotuning): gwdown swap de orientacao
//     (gwdownT=dresT@gel + transpose) + packA_tA_tiled KB16 nos
//     restantes dW. Toggle FORJA_DW=base|comb (default comb);
//     modo "ab" alterna bracos passo a passo no mesmo processo.
// Modos: treinar (L2 60 passos) | bench (L12) | gradcheck (LN+atencao FD)
#include "forja_kernels.hpp"

static const int M=1024, D=384, H=6, DH=64, FF=1536, T=128, B=8, VOC=256;
// MoE-Lite iso-parametros: partilhado 512 + 4 especialistas 255 (FFN densa=1536)
static const int E=4, HSH=512, HEX=255;
// Toggles FFL (env): FORJA_MOE=top1|top2, FORJA_ENGRAM=1, FORJA_INT8=1
static int MOE_K=0; static bool ENGRAM_ON=false, INT8_ON=false;
static const int* TOK_PTR=nullptr; // tokens do passo (Engram causal)
static mt19937 rng(42);
static vector<float> rnd(size_t n, float s){
  normal_distribution<float> nd(0,s); vector<float> v(n);
  for(auto&x:v)x=nd(rng); return v;
}
static vector<float> zeros(size_t n){ return vector<float>(n,0.f); }
static vector<float> ones(size_t n){ return vector<float>(n,1.f); }
static map<string,double> TIM;
struct Timer{string n;chrono::high_resolution_clock::time_point t;
  Timer(string n_):n(n_),t(chrono::high_resolution_clock::now()){}
  ~Timer(){TIM[n]+=chrono::duration<double>(chrono::high_resolution_clock::now()-t).count();}};

// ---------- INT8 W8A8 bloco128 (kernel forja-quant, so forward) ----------
// A escala (linha,blocoK) u8=i8+128; B escala (coluna,blocoK) pack VNNI.
// Exige K%128==0, N%16==0, M%4==0 e AVX512-VNNI; fora disso fallback
// honesto p/ dispatch BF16/FP32/scalar (impresso no arranque).
static bool cpu_vnni_caps(){
  unsigned eax,ebx,ecx,edx;
  if(__get_cpuid_max(0,nullptr)<7) return false;
  __cpuid_count(7,0,eax,ebx,ecx,edx);
  return (ecx&(1u<<11)) && cpu_avx512fma();
}
struct Int8B{ vector<int8_t> pack; vector<float> scale; vector<int> colsum; int blk=128; };
__attribute__((target("avx512f,avx512bw")))
static void quant_int8_A(const float*A,uint8_t*Q,float*sc,int Mm,int K,int blk){
  int nb=K/blk;
  #pragma omp parallel for schedule(static)
  for(int m=0;m<Mm;m++) for(int b=0;b<nb;b++){ const float*x=A+(size_t)m*K+b*blk;
    __m512 vm=_mm512_setzero_ps(); __m512i sign=_mm512_set1_epi32(0x7fffffff);
    for(int k=0;k<blk;k+=16) vm=_mm512_max_ps(vm,_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x+k)),sign)));
    float mx=_mm512_reduce_max_ps(vm); sc[(size_t)m*nb+b]=mx>0?mx/127.0f:1.0f;
    __m512 inv=_mm512_set1_ps(mx>0?127.0f/mx:0.0f);
    for(int k=0;k<blk;k+=16){ __m512i q=_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x+k),inv));
      q=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),q));
      q=_mm512_add_epi32(q,_mm512_set1_epi32(128));
      _mm_storeu_si128((__m128i*)(Q+(size_t)m*K+b*blk+k),_mm512_cvtepi32_epi8(q)); } } }
__attribute__((target("avx512f,avx512bw")))
static void quant_pack_int8_B(const float*B,Int8B&o,int N,int K,int blk,vector<int8_t>&row){
  int nb=K/blk; o.blk=blk; o.scale.assign((size_t)nb*N,0); o.colsum.assign((size_t)nb*N,0);
  o.pack.assign((size_t)nb*(blk/4)*(N/16)*64,0); row.assign((size_t)K*N,0);
  __m512i sign=_mm512_set1_epi32(0x7fffffff);
  #pragma omp parallel for schedule(static)
  for(int b=0;b<nb;b++) for(int nb16=0;nb16<N/16;nb16++){
    __m512 vm=_mm512_setzero_ps();
    for(int k=0;k<blk;k++) vm=_mm512_max_ps(vm,_mm512_castsi512_ps(_mm512_and_si512(
      _mm512_castps_si512(_mm512_loadu_ps(B+(size_t)(b*blk+k)*N+nb16*16)),sign)));
    float mxv[16]; _mm512_storeu_ps(mxv,vm); float invv[16];
    for(int n=0;n<16;n++){ o.scale[(size_t)b*N+nb16*16+n]=mxv[n]>0?mxv[n]/127.0f:1.0f;
      invv[n]=mxv[n]>0?127.0f/mxv[n]:0.0f; }
    __m512 inv=_mm512_loadu_ps(invv); __m512i cs=_mm512_setzero_si512();
    for(int k=0;k<blk;k++){ __m512i q=_mm512_cvtps_epi32(_mm512_mul_ps(
        _mm512_loadu_ps(B+(size_t)(b*blk+k)*N+nb16*16),inv));
      q=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),q));
      cs=_mm512_add_epi32(cs,q);
      _mm_storeu_si128((__m128i*)(&row[(size_t)(b*blk+k)*N+nb16*16]),_mm512_cvtepi32_epi8(q)); }
    _mm512_storeu_si512(&o.colsum[(size_t)b*N+nb16*16],cs); }
  #pragma omp parallel for schedule(static)
  for(int b=0;b<nb;b++) for(int k4=0;k4<blk/4;k4++) for(int nb16=0;nb16<N/16;nb16++)
    for(int nn=0;nn<16;nn++) for(int kk=0;kk<4;kk++)
      o.pack[(((size_t)b*(blk/4)+k4)*(N/16)+nb16)*64+nn*4+kk]=
        row[(size_t)(b*blk+k4*4+kk)*N+nb16*16+nn]; }
__attribute__((target("avx512f,avx512vnni,avx512bw")))
static void gemm_int8_vnni(const uint8_t*A,const float*sa,const Int8B&B,float*C,int Mm,int N,int K){
  int blk=B.blk, nb=K/blk;
  #pragma omp parallel for schedule(static)
  for(int m0=0;m0<Mm;m0+=4){ for(int i=0;i<4;i++) for(int n=0;n<N;n++) C[(size_t)(m0+i)*N+n]=0;
    for(int b=0;b<nb;b++) for(int nb16=0;nb16<N/16;nb16++){
      __m512i acc[4]; for(int i=0;i<4;i++)acc[i]=_mm512_setzero_si512();
      const int8_t*pp=&B.pack[((size_t)b*(blk/4))*(N/16)*64+nb16*64];
      for(int k4=0;k4<blk/4;k4++){ __m512i bv=_mm512_loadu_si512(pp+(size_t)k4*(N/16)*64);
        for(int i=0;i<4;i++){ uint32_t av; memcpy(&av,A+(size_t)(m0+i)*K+b*blk+k4*4,4);
          acc[i]=_mm512_dpbusd_epi32(acc[i],_mm512_set1_epi32((int)av),bv); } }
      __m512i cs=_mm512_mullo_epi32(_mm512_loadu_si512(&B.colsum[(size_t)b*N+nb16*16]),_mm512_set1_epi32(128));
      __m512 sb=_mm512_loadu_ps(&B.scale[(size_t)b*N+nb16*16]);
      for(int i=0;i<4;i++){ float*c=C+(size_t)(m0+i)*N+nb16*16;
        __m512 sc=_mm512_mul_ps(_mm512_set1_ps(sa[(size_t)(m0+i)*nb+b]),sb);
        _mm512_storeu_ps(c,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc[i],cs)),sc,_mm512_loadu_ps(c))); }
    } } }
static bool int8_ativo(){ return INT8_ON && cpu_vnni_caps(); }
// GEMM forward: INT8 real quando ligado+forma compativel, senao dispatch.
static void gemm_fwd(const float*a,const float*b,float*c,int Mm,int N,int K,
                     const uint32_t*ap=nullptr,const uint32_t*bp=nullptr){
  if(int8_ativo() && K%128==0 && N%16==0 && Mm%4==0){
    static thread_local vector<uint8_t> qa; static thread_local vector<float> sa;
    static thread_local Int8B qb; static thread_local vector<int8_t> row;
    qa.assign((size_t)Mm*K,0); sa.assign((size_t)Mm*(K/128),0);
    quant_int8_A(a,qa.data(),sa.data(),Mm,K,128);
    quant_pack_int8_B(b,qb,N,K,128,row); // peso muda cada passo: pack incluido
    gemm_int8_vnni(qa.data(),sa.data(),qb,c,Mm,N,K);
    return;
  }
  forja_gemm2(a,b,c,Mm,N,K,false,false,ap,bp);
}

static AttnLayout layout_qkv(){
  AttnLayout a; a.B=B;a.H=H;a.T=T;a.dh=DH;
  a.bstride_qkv=T*3*D; a.hstride_qkv=DH; a.srow_qkv=3*D;
  a.off_q=0; a.off_k=D; a.off_v=2*D;
  a.bstride_o=T*D; a.hstride_o=DH; a.srow_o=D;
  return a;
}

struct Bloco{
  vector<float> ln1g,ln1b,wqkv,wo,ln2g,ln2b,wup,wdown;
  vector<float> gln1g,gln1b,gwqkv,gwo,gln2g,gln2b,gwup,gwdown;
  // MoE (so alocados se MOE_K>0): router, partilhado, especialistas
  vector<float> wr,br,wsh1,bsh1,wsh2,bsh2,w1,b1,w2,b2;
  vector<float> gwr,gbr,gwsh1,gbsh1,gwsh2,gbsh2,gw1,gb1,gw2,gb2;
  PesoPack pqkv,po,pup,pdown;
  Bloco(){
    ln1g=ones(D);ln1b=zeros(D);ln2g=ones(D);ln2b=zeros(D);
    wqkv=rnd((size_t)D*3*D,1.f/sqrtf(D)); wo=rnd((size_t)D*D,1.f/sqrtf(D));
    if(MOE_K<=0){ wup=rnd((size_t)D*FF,1.f/sqrtf(D)); wdown=rnd((size_t)FF*D,1.f/sqrtf(FF)); }
    gln1g=zeros(D);gln1b=zeros(D);gln2g=zeros(D);gln2b=zeros(D);
    gwqkv=zeros((size_t)D*3*D);gwo=zeros((size_t)D*D);
    if(MOE_K<=0){ gwup=zeros((size_t)D*FF);gwdown=zeros((size_t)FF*D); }
    if(MOE_K>0){
      wr=rnd((size_t)D*E,1.f/sqrtf(D)); br=zeros(E);
      wsh1=rnd((size_t)D*HSH,1.f/sqrtf(D)); bsh1=zeros(HSH);
      wsh2=rnd((size_t)HSH*D,1.f/sqrtf(HSH)); bsh2=zeros(D);
      w1=rnd((size_t)E*D*HEX,1.f/sqrtf(D)); b1=zeros(E*HEX);
      w2=rnd((size_t)E*HEX*D,1.f/sqrtf(HEX)); b2=zeros(E*D);
      gwr=zeros(wr.size());gbr=zeros(E);
      gwsh1=zeros(wsh1.size());gbsh1=zeros(HSH);
      gwsh2=zeros(wsh2.size());gbsh2=zeros(D);
      gw1=zeros(w1.size());gb1=zeros(E*HEX);
      gw2=zeros(w2.size());gb2=zeros(E*D);
    }
  }
  void refresh_packs(){ Timer _t("pack_pesos"); if(!getenv("FORJA_PREPACK"))return;
    pqkv.refresh(wqkv.data(),D,3*D); po.refresh(wo.data(),D,D);
    if(MOE_K<=0){ pup.refresh(wup.data(),D,FF); pdown.refresh(wdown.data(),FF,D); }
  }
};
// Ativacoes guardadas por camada (~30MB/camada, sem recomputo)
struct Buf{
  vector<float> res2=zeros((size_t)M*D), x1=zeros((size_t)M*D), qkv=zeros((size_t)M*3*D);
  vector<float> attn=zeros((size_t)M*D), proj=zeros((size_t)M*D), x2=zeros((size_t)M*D);
  vector<float> up=zeros((size_t)M*FF), gel=zeros((size_t)M*FF), down=zeros((size_t)M*D);
  vector<float> res3=zeros((size_t)M*D);
  vector<float> mean1=zeros(M),rstd1=zeros(M),mean2=zeros(M),rstd2=zeros(M);
  vector<float> Lattn=zeros((size_t)B*H*T);
  vector<uint32_t> x1bf=vector<uint32_t>((size_t)(M/MR)*MR*(D/2));
  vector<uint32_t> x2bf=vector<uint32_t>((size_t)(M/MR)*MR*(D/2));
  vector<uint32_t> gelbf=vector<uint32_t>((size_t)(M/MR)*MR*(FF/2));
  // backward (reutilizados)
  vector<float> dgel=zeros((size_t)M*FF), dup=zeros((size_t)M*FF);
  vector<float> dx2=zeros((size_t)M*D), dattn=zeros((size_t)M*D);
  vector<float> dqkv=zeros((size_t)M*3*D), dx1=zeros((size_t)M*D);
  vector<float> dln=zeros((size_t)M*D), dx=zeros((size_t)M*D);
  // scratch familia dW combinada: pack tiled (m=D,K=M) + tmp swap gwdown
  // MoE agrupado (slots=M*MOE_K; alocados p/ k=2 max)
  vector<float> mlogits, mprobs, mtopw, mw_s, mhsh_pre, mhsh_gel;
  vector<float> magrup, mhex_pre, mhex_gel, myex;
  vector<float> mdyex, mdhex, mdagrup, mdhsh, mdlogits;
  vector<int> mtopi, mtok_s, mpos;
  int mcont[E]={0,0,0,0};
  vector<uint32_t> dwap=vector<uint32_t>((size_t)D*(M/2));
  vector<float> dwtmp=zeros((size_t)D*FF);
};
// Toggle familia dW + profiler por operador dentro do passo real.
// op: 0=gwdown 1=gwup 2=gwo 3=gwqkv. Braco: 0=base 1=combinada.
static bool DW_COMB=true;
static double DW_T[2][4]={}; static long DW_N[2][4]={};
static void dw_gemm(const float* a,const float* b,float* c,int m,int n,Buf& buf,int op){
  auto t0=chrono::high_resolution_clock::now();
  if(!DW_COMB){
    forja_gemm2(a,b,c,m,n,M,true,false);
  }else if(op==0){ // gwdown swap: evita pack gather stride FF=1536
    forja_gemm2(b,a,buf.dwtmp.data(),n,m,M,true,false);
    transpose_blocked(buf.dwtmp.data(),c,n,m);
  }else if(calibrated_path()==Path::BF16){
    packA_tA_tiled(a,buf.dwap.data(),m,M,m,16);
    forja_gemm2(a,b,c,m,n,M,true,false,buf.dwap.data(),nullptr);
  }else{
    forja_gemm2(a,b,c,m,n,M,true,false); // fallback FP32/scalar
  }
  int arm=DW_COMB?1:0;
  DW_T[arm][op]+=chrono::duration<double>(chrono::high_resolution_clock::now()-t0).count();
  DW_N[arm][op]++;
}
static vector<float> zeroM=zeros((size_t)M*D);
static void buf_init_moe(Buf& buf){
  if(MOE_K<=0) return;
  buf.mlogits=zeros((size_t)M*E); buf.mprobs=zeros((size_t)M*E);
  buf.mtopw=zeros(2*M); buf.mw_s=zeros(2*M); buf.mtopi.assign(2*M,0);
  buf.mtok_s.assign(2*M,0); buf.mpos.assign(E+1,0);
  buf.mhsh_pre=zeros((size_t)M*HSH); buf.mhsh_gel=zeros((size_t)M*HSH);
  buf.magrup=zeros((size_t)2*M*D); buf.mhex_pre=zeros((size_t)2*M*HEX);
  buf.mhex_gel=zeros((size_t)2*M*HEX); buf.myex=zeros((size_t)2*M*D);
  buf.mdyex=zeros((size_t)2*M*D); buf.mdhex=zeros((size_t)2*M*HEX);
  buf.mdagrup=zeros((size_t)2*M*D); buf.mdhsh=zeros((size_t)M*HSH);
  buf.mdlogits=zeros((size_t)M*E);
}

__attribute__((target("avx512f,fma")))
static void gelu_bwd_vec(const float* up,const float* dgel,float* dup,size_t n){
#pragma omp parallel for schedule(static)
  for(size_t i=0;i<n;i+=16){
    __m512 x=_mm512_loadu_ps(&up[i]);
    __m512 c=_mm512_set1_ps(0.7978845608f);
    __m512 u=_mm512_mul_ps(c,_mm512_fmadd_ps(_mm512_set1_ps(0.044715f),_mm512_mul_ps(x,_mm512_mul_ps(x,x)),x));
    __m512 e=exp_ps(_mm512_mul_ps(_mm512_set1_ps(2.f),u));
    __m512 th=_mm512_sub_ps(_mm512_set1_ps(1.f),_mm512_div_ps(_mm512_set1_ps(2.f),_mm512_add_ps(e,_mm512_set1_ps(1.f))));
    __m512 du=_mm512_mul_ps(c,_mm512_fmadd_ps(_mm512_set1_ps(0.134145f),_mm512_mul_ps(x,x),_mm512_set1_ps(1.f)));
    __m512 d=_mm512_add_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f),_mm512_mul_ps(x,_mm512_mul_ps(_mm512_sub_ps(_mm512_set1_ps(1.f),_mm512_mul_ps(th,th)),du))),
                             _mm512_mul_ps(_mm512_set1_ps(0.5f),_mm512_add_ps(_mm512_set1_ps(1.f),th)));
    _mm512_storeu_ps(&dup[i],_mm512_mul_ps(_mm512_loadu_ps(&dgel[i]),d));
  }
}

static void gelu_bwd_scalar(const float* up,const float* dgel,float* dup,size_t n){
  const float c=0.7978845608f;
#pragma omp parallel for schedule(static)
  for(size_t i=0;i<n;i++){
    float x=up[i];
    float u=c*(x+0.044715f*x*x*x);
    float th=tanhf(u);
    float du=c*(1.0f+0.134145f*x*x);
    float d=0.5f*(1.0f+th)+0.5f*x*(1.0f-th*th)*du;
    dup[i]=dgel[i]*d;
  }
}
static void gelu_bwd(const float* up,const float* dgel,float* dup,size_t n){
  if(calibrated_path()==Path::SCALAR) gelu_bwd_scalar(up,dgel,dup,n);
  else gelu_bwd_vec(up,dgel,dup,n);
}


// ---------- MoE agrupado top-k (fwd+bwd, sem aux, sem padding) ----------
// Router FP32 (logits decidem quem computa), counting-sort exato,
// GEMM por especialista com M_e real, scatter ponderado. Backward manual
// completo incl. router (softmax+renorm top-k). GELU escalar (HEX=255
// nao e multiplo de 16; custo trivial face as GEMMs).
static inline float gelu1f(float v){
  float z=0.7978845608f*(v+0.044715f*v*v*v);
  return 0.5f*v*(1.0f+tanhf(z));
}
static void bias_gelu_rows(float* x,const float* b,int rows,int W){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<rows;i++){ float*r=x+(size_t)i*W;
    for(int j=0;j<W;j++) r[j]=gelu1f(r[j]+b[j]); }
}
static void moe_fwd(Bloco& bl, Buf& buf){
  int k=MOE_K;
  gemm_fp32(buf.x2.data(),bl.wr.data(),buf.mlogits.data(),M,E,D,false,false);
  for(int e=0;e<E;e++) buf.mcont[e]=0;
  for(int i=0;i<M;i++){
    float l[E],mx=-1e30f;
    for(int e=0;e<E;e++){ l[e]=buf.mlogits[i*E+e]+bl.br[e]; mx=max(mx,l[e]); }
    float pr[E],sm=0;
    for(int e=0;e<E;e++){ pr[e]=expf(l[e]-mx); sm+=pr[e]; }
    for(int e=0;e<E;e++) buf.mprobs[i*E+e]=pr[e]/sm;
    int idx[E]={0,1,2,3};
    sort(idx,idx+E,[&](int a,int b){return pr[a]>pr[b];});
    float sw=0; for(int t=0;t<k;t++) sw+=pr[idx[t]];
    for(int t=0;t<k;t++){ buf.mtopi[i*k+t]=idx[t];
      buf.mtopw[i*k+t]=pr[idx[t]]/sw; buf.mcont[idx[t]]++; }
  }
  buf.mpos[0]=0;
  for(int e=0;e<E;e++) buf.mpos[e+1]=buf.mpos[e]+buf.mcont[e];
  int cursor[E]; for(int e=0;e<E;e++) cursor[e]=buf.mpos[e];
  for(int i=0;i<M;i++) for(int t=0;t<k;t++){
    int e=buf.mtopi[i*k+t],pos=cursor[e]++;
    buf.mtok_s[pos]=i; buf.mw_s[pos]=buf.mtopw[i*k+t]; }
  // partilhado -> down (+bsh2)
  gemm_fwd(buf.x2.data(),bl.wsh1.data(),buf.mhsh_pre.data(),M,HSH,D);
  memcpy(buf.mhsh_gel.data(),buf.mhsh_pre.data(),(size_t)M*HSH*4);
  bias_gelu_rows(buf.mhsh_gel.data(),bl.bsh1.data(),M,HSH);
  gemm_fwd(buf.mhsh_gel.data(),bl.wsh2.data(),buf.down.data(),M,D,HSH);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<M;i++){ float*r=buf.down.data()+(size_t)i*D;
    for(int j=0;j<D;j++) r[j]+=bl.bsh2[j]; }
  // especialistas agrupados
  for(int e=0;e<E;e++){
    int ini=buf.mpos[e],cnt=buf.mcont[e]; if(cnt<=0) continue;
    float* agrup=buf.magrup.data()+(size_t)ini*D;
    #pragma omp parallel for schedule(static)
    for(int r=0;r<cnt;r++)
      memcpy(agrup+(size_t)r*D,buf.x2.data()+(size_t)buf.mtok_s[ini+r]*D,D*4);
    float* hexpre=buf.mhex_pre.data()+(size_t)ini*HEX;
    float* hexgel=buf.mhex_gel.data()+(size_t)ini*HEX;
    float* yex=buf.myex.data()+(size_t)ini*D;
    gemm_fwd(agrup,bl.w1.data()+(size_t)e*D*HEX,hexpre,cnt,HEX,D);
    memcpy(hexgel,hexpre,(size_t)cnt*HEX*4);
    bias_gelu_rows(hexgel,bl.b1.data()+(size_t)e*HEX,cnt,HEX);
    gemm_fwd(hexgel,bl.w2.data()+(size_t)e*HEX*D,yex,cnt,D,HEX);
    const float* b2e=bl.b2.data()+(size_t)e*D;
    for(int r=0;r<cnt;r++){ // scatter serial: tokens repetem (top2)
      float w=buf.mw_s[ini+r];
      float* dst=buf.down.data()+(size_t)buf.mtok_s[ini+r]*D;
      const float* y=yex+(size_t)r*D;
      for(int j=0;j<D;j++) dst[j]+=w*(y[j]+b2e[j]); }
  }
}
// dres = d(down); preenche buf.dx2 e grads MoE (acumula, Adam zera)
static void moe_bwd(Bloco& bl, Buf& buf, const float* dres){
  int k=MOE_K;
  // partilhado
  for(int i=0;i<M;i++){ const float*r=dres+(size_t)i*D;
    for(int j=0;j<D;j++) bl.gbsh2[j]+=r[j]; }
  forja_gemm2(buf.mhsh_gel.data(),dres,bl.gwsh2.data(),HSH,D,M,true,false);
  forja_gemm2(dres,bl.wsh2.data(),buf.mdhsh.data(),M,HSH,D,false,true);
  // gelu bwd: pre+bias e a entrada; mdhsh vira d(pre)
  { vector<float> preb((size_t)M*HSH);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<M;i++){ const float*r=buf.mhsh_pre.data()+(size_t)i*HSH;
      float*o=preb.data()+(size_t)i*HSH;
      for(int j=0;j<HSH;j++) o[j]=r[j]+bl.bsh1[j]; }
    gelu_bwd_scalar(preb.data(),buf.mdhsh.data(),buf.mdhsh.data(),(size_t)M*HSH); }
  for(int i=0;i<M;i++){ const float*r=buf.mdhsh.data()+(size_t)i*HSH;
    for(int j=0;j<HSH;j++) bl.gbsh1[j]+=r[j]; }
  forja_gemm2(buf.x2.data(),buf.mdhsh.data(),bl.gwsh1.data(),D,HSH,M,true,false);
  forja_gemm2(buf.mdhsh.data(),bl.wsh1.data(),buf.dx2.data(),M,D,HSH,false,true);
  // especialistas + router
  fill(buf.mdlogits.begin(),buf.mdlogits.end(),0.f);
  vector<float> dwslot(2*M,0.f);
  for(int e=0;e<E;e++){
    int ini=buf.mpos[e],cnt=buf.mcont[e]; if(cnt<=0) continue;
    float* dyex=buf.mdyex.data()+(size_t)ini*D;
    const float* b2e=bl.b2.data()+(size_t)e*D;
    float* gb2e=bl.gb2.data()+(size_t)e*D;
    for(int r=0;r<cnt;r++){
      int tok=buf.mtok_s[ini+r]; float w=buf.mw_s[ini+r];
      const float* dr=dres+(size_t)tok*D;
      const float* y=buf.myex.data()+(size_t)(ini+r)*D;
      float* dy=dyex+(size_t)r*D; double dws=0;
      for(int j=0;j<D;j++){ dy[j]=w*dr[j]; gb2e[j]+=w*dr[j];
        dws+=(double)dr[j]*(y[j]+b2e[j]); }
      dwslot[ini+r]=(float)dws; }
    float* hexgel=buf.mhex_gel.data()+(size_t)ini*HEX;
    float* dhex=buf.mdhex.data()+(size_t)ini*HEX;
    forja_gemm2(hexgel,dyex,bl.gw2.data()+(size_t)e*HEX*D,HEX,D,cnt,true,false);
    forja_gemm2(dyex,bl.w2.data()+(size_t)e*HEX*D,dhex,cnt,HEX,D,false,true);
    { vector<float> preb((size_t)cnt*HEX);
      const float* hp=buf.mhex_pre.data()+(size_t)ini*HEX;
      const float* b1e=bl.b1.data()+(size_t)e*HEX;
      #pragma omp parallel for schedule(static)
      for(int i=0;i<cnt;i++){ const float*r=hp+(size_t)i*HEX;
        float*o=preb.data()+(size_t)i*HEX;
        for(int j=0;j<HEX;j++) o[j]=r[j]+b1e[j]; }
      gelu_bwd_scalar(preb.data(),dhex,dhex,(size_t)cnt*HEX); }
    float* gb1e=bl.gb1.data()+(size_t)e*HEX;
    for(int r=0;r<cnt;r++){ const float*row=dhex+(size_t)r*HEX;
      for(int j=0;j<HEX;j++) gb1e[j]+=row[j]; }
    float* agrup=buf.magrup.data()+(size_t)ini*D;
    float* dagrup=buf.mdagrup.data()+(size_t)ini*D;
    forja_gemm2(agrup,dhex,bl.gw1.data()+(size_t)e*D*HEX,D,HEX,cnt,true,false);
    forja_gemm2(dhex,bl.w1.data()+(size_t)e*D*HEX,dagrup,cnt,D,HEX,false,true);
    for(int r=0;r<cnt;r++){ // scatter-add serial
      float* dst=buf.dx2.data()+(size_t)buf.mtok_s[ini+r]*D;
      const float* src=dagrup+(size_t)r*D;
      for(int j=0;j<D;j++) dst[j]+=src[j]; }
  }
  // router: dw -> dprob (renorm) -> dlogits (softmax)
  // dw por (token,slot): reconstruir de dwslot via posicoes agrupadas
  vector<float> dw_tok(2*M,0.f);
  for(int e=0;e<E;e++) for(int s2=buf.mpos[e];s2<buf.mpos[e+1];s2++){
    int tok=buf.mtok_s[s2];
    for(int t=0;t<k;t++) if(buf.mtopi[tok*k+t]==e) dw_tok[tok*k+t]=dwslot[s2];
  }
  for(int i=0;i<M;i++){
    float sw=0; for(int t=0;t<k;t++) sw+=buf.mprobs[i*E+buf.mtopi[i*k+t]];
    float dp[E]={0,0,0,0}; float mean_dw=0;
    for(int t=0;t<k;t++) mean_dw+=dw_tok[i*k+t]*buf.mtopw[i*k+t];
    for(int t=0;t<k;t++) dp[buf.mtopi[i*k+t]]=(dw_tok[i*k+t]-mean_dw)/sw;
    float dot=0; for(int e=0;e<E;e++) dot+=buf.mprobs[i*E+e]*dp[e];
    for(int e=0;e<E;e++)
      buf.mdlogits[i*E+e]=buf.mprobs[i*E+e]*(dp[e]-dot);
  }
  for(int i=0;i<M;i++) for(int e=0;e<E;e++) bl.gbr[e]+=buf.mdlogits[i*E+e];
  forja_gemm2(buf.x2.data(),buf.mdlogits.data(),bl.gwr.data(),D,E,M,true,false);
  { vector<float> dxr((size_t)M*D);
    forja_gemm2(buf.mdlogits.data(),bl.wr.data(),dxr.data(),M,D,E,false,true);
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<(size_t)M*D;i++) buf.dx2[i]+=dxr[i]; }
}

static void bloco_fwd(Bloco& bl, Buf& buf, const float* res){ Timer _t("fwd_bloco");
  fused_add_ln_384_stats(res, zeroM.data(), buf.res2.data(), buf.x1.data(),
      buf.x1bf.data(), bl.ln1g.data(), bl.ln1b.data(),
      buf.mean1.data(), buf.rstd1.data(), M, 1e-5f);
  // res2 = res (copia do kernel); sera sobrescrito res+proj abaixo.
  // Guardar entrada p/ LN1 bwd: res original e res3 da camada anterior /
  // embedding, passado de novo no bwd (ponteiro, sem copia).
  gemm_fwd(buf.x1.data(), bl.wqkv.data(), buf.qkv.data(), M, 3*D, D,
              buf.x1bf.data(), bl.pqkv.fwd());
  attn_fwd_layout(buf.qkv.data(), buf.attn.data(), buf.Lattn.data(), layout_qkv());
  gemm_fwd(buf.attn.data(), bl.wo.data(), buf.proj.data(), M, D, D,
              nullptr, bl.po.fwd());
  fused_add_ln_384_stats(res, buf.proj.data(), buf.res2.data(), buf.x2.data(),
      buf.x2bf.data(), bl.ln2g.data(), bl.ln2b.data(),
      buf.mean2.data(), buf.rstd2.data(), M, 1e-5f);
  if(MOE_K>0){ Timer _tm("moe_fwd"); moe_fwd(bl,buf); }
  else{
    gemm_fwd(buf.x2.data(), bl.wup.data(), buf.up.data(), M, FF, D,
                buf.x2bf.data(), bl.pup.fwd());
    fused_gelu_bf16(buf.up.data(), buf.gel.data(), buf.gelbf.data(), M, FF);
    gemm_fwd(buf.gel.data(), bl.wdown.data(), buf.down.data(), M, D, FF,
                buf.gelbf.data(), bl.pdown.fwd());
  }
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<(size_t)M*D;i++) buf.res3[i]=buf.res2[i]+buf.down[i];
}

// dres3 entra em buf.dx (buffer reutilizado como acumulador dres);
// saida: grad da entrada em buf.dx. res_in = entrada do bloco.
static void bloco_bwd(Bloco& bl, Buf& buf, const float* res_in){ Timer _t("bwd_bloco");
  float* dres = buf.dx.data(); // dres3 -> dres2 acumulado -> dx final
  if(MOE_K>0){ Timer _tm("moe_bwd"); moe_bwd(bl,buf,dres); }
  else{
  // down=gel@wdown: gwdown, dgel
  dw_gemm(buf.gel.data(), dres, bl.gwdown.data(), FF, D, buf, 0);
  forja_gemm2(dres, bl.wdown.data(), buf.dgel.data(), M, FF, D,
              false,true, nullptr, bl.pdown.bwd());
  { Timer _tg("gelu_bwd"); gelu_bwd(buf.up.data(),buf.dgel.data(),buf.dup.data(),(size_t)M*FF); }
  dw_gemm(buf.x2.data(), buf.dup.data(), bl.gwup.data(), D, FF, buf, 1);
  forja_gemm2(buf.dup.data(), bl.wup.data(), buf.dx2.data(), M, D, FF,
              false,true, nullptr, bl.pup.bwd());
  }
  // LN2 bwd fundido: dln soma ao residual (dres)
  { Timer _tl("ln_bwd");
    ln_bwd_fused_384(buf.res2.data(), buf.dx2.data(), bl.ln2g.data(),
        buf.mean2.data(), buf.rstd2.data(), buf.dln.data(),
        bl.gln2g.data(), bl.gln2b.data(), M); }
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<(size_t)M*D;i++) dres[i]+=buf.dln[i];
  // proj=attn@wo (dproj=dres)
  dw_gemm(buf.attn.data(), dres, bl.gwo.data(), D, D, buf, 2);
  forja_gemm2(dres, bl.wo.data(), buf.dattn.data(), M, D, D,
              false,true, nullptr, bl.po.bwd());
  { Timer _ta("attn_bwd");
    attn_bwd_layout(buf.qkv.data(), buf.attn.data(), buf.dattn.data(),
                    buf.Lattn.data(), buf.dqkv.data(), layout_qkv()); }
  dw_gemm(buf.x1.data(), buf.dqkv.data(), bl.gwqkv.data(), D, 3*D, buf, 3);
  forja_gemm2(buf.dqkv.data(), bl.wqkv.data(), buf.dx1.data(), M, D, 3*D,
              false,true, nullptr, bl.pqkv.bwd());
  { Timer _tl("ln_bwd");
    ln_bwd_fused_384(res_in, buf.dx1.data(), bl.ln1g.data(),
        buf.mean1.data(), buf.rstd1.data(), buf.dln.data(),
        bl.gln1g.data(), bl.gln1b.data(), M); }
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<(size_t)M*D;i++) dres[i]+=buf.dln[i];
}


// ---------- Engram minimo (apos bloco 2) ----------
// N-gramas causais 2/3/4 -> 3 tabelas 8192x32 (hash FNV, 2 hashes/ordem
// do desenho completo fica p/ depois), concat 96 -> proj 96xD, gate
// escalar/token sigmoid(h.wg/sqrt(D)): res += gate*(r@W).
// Backward completo; tabelas com Adam denso (grad esparso, wd=0) —
// limite conhecido vs SparseAdam do desenho.
static const int ENG_TAB=8192, ENG_DIM=32, ENG_ORD=3, ENG_R=ENG_ORD*ENG_DIM;
struct Engram{
  vector<float> tab[ENG_ORD], gtab[ENG_ORD], W, gW, wg, gwg;
  vector<int> ids; vector<float> r, proj, gate, hsave;
  Engram(){
    for(int o=0;o<ENG_ORD;o++){ tab[o]=rnd((size_t)ENG_TAB*ENG_DIM,0.02f);
      gtab[o]=zeros((size_t)ENG_TAB*ENG_DIM); }
    W=rnd((size_t)ENG_R*D,1.f/sqrtf(ENG_R)); gW=zeros(W.size());
    wg=zeros(D); gwg=zeros(D);
    ids.assign((size_t)M*ENG_ORD,0); r=zeros((size_t)M*ENG_R);
    proj=zeros((size_t)M*D); gate=zeros(M); hsave=zeros((size_t)M*D);
  }
  static int hash_ngram(const int* tok,int i,int ordem){
    int pos=i%T, ini=i-pos;
    uint64_t h=1469598103934665603ULL ^ (uint64_t)(ordem*2654435761u);
    for(int t=ordem-1;t>=0;t--){
      int id=(pos-t>=0)?tok[ini+pos-t]:0;
      h^=(uint64_t)(id+1); h*=1099511628211ULL; }
    return (int)(h%ENG_TAB);
  }
  void fwd(float* res){ // in-place sobre res3 do bloco 2
    memcpy(hsave.data(),res,(size_t)M*D*4);
    for(int i=0;i<M;i++) for(int o=0;o<ENG_ORD;o++){
      int id=hash_ngram(TOK_PTR,i,o+2); ids[i*ENG_ORD+o]=id;
      memcpy(&r[(size_t)i*ENG_R+o*ENG_DIM],&tab[o][(size_t)id*ENG_DIM],ENG_DIM*4); }
    gemm_fwd(r.data(),W.data(),proj.data(),M,D,ENG_R);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<M;i++){
      double a=0; const float*h=&hsave[(size_t)i*D];
      for(int j=0;j<D;j++) a+=(double)h[j]*wg[j];
      float g=1.f/(1.f+expf(-(float)(a/sqrt((double)D)))); gate[i]=g;
      float*dst=res+(size_t)i*D; const float*pr=&proj[(size_t)i*D];
      for(int j=0;j<D;j++) dst[j]+=g*pr[j]; }
  }
  // dres entra (grad da saida), sai grad da entrada h
  void bwd(vector<float>& dres){
    vector<float> dproj((size_t)M*D), dh=dres;
    for(int i=0;i<M;i++){
      const float*dr=&dres[(size_t)i*D]; const float*pr=&proj[(size_t)i*D];
      const float*h=&hsave[(size_t)i*D]; float g=gate[i];
      double dgate=0;
      for(int j=0;j<D;j++){ dproj[(size_t)i*D+j]=g*dr[j]; dgate+=(double)dr[j]*pr[j]; }
      float da=(float)(dgate*g*(1-g)/sqrt((double)D));
      float*dh_i=&dh[(size_t)i*D];
      for(int j=0;j<D;j++){ gwg[j]+=da*h[j]; dh_i[j]+=da*wg[j]; } }
    forja_gemm2(r.data(),dproj.data(),gW.data(),ENG_R,D,M,true,false);
    vector<float> dr((size_t)M*ENG_R);
    forja_gemm2(dproj.data(),W.data(),dr.data(),M,ENG_R,D,false,true);
    for(int i=0;i<M;i++) for(int o=0;o<ENG_ORD;o++){
      float*dst=&gtab[o][(size_t)ids[i*ENG_ORD+o]*ENG_DIM];
      const float*src=&dr[(size_t)i*ENG_R+o*ENG_DIM];
      for(int j=0;j<ENG_DIM;j++) dst[j]+=src[j]; }
    dres.swap(dh);
  }
};
static Engram* ENGRAM=nullptr;

struct Adam{
  struct Item{float *p,*g; vector<float> m,v; float wd;};
  vector<Item> items; int t=0;
  void reg(vector<float>&p,vector<float>&g,float wd){
    items.push_back({p.data(),g.data(),zeros(p.size()),zeros(p.size()),wd});
  }
  double gradnorm(){
    double gn=0;
    for(auto&it:items){
      double s=0;
      #pragma omp parallel for reduction(+:s) schedule(static)
      for(size_t i=0;i<it.m.size();i++)s+=(double)it.g[i]*it.g[i];
      gn+=s;
    }
    return sqrt(gn);
  }
  __attribute__((target("avx512f,fma")))
  static void step_vec(float* p,float* g,float* m,float* v,size_t n,
                       float lr,float escala,float wd,float c1,float c2){
    const __m512 b1=_mm512_set1_ps(0.9f),b2=_mm512_set1_ps(0.95f);
    const __m512 ob1=_mm512_set1_ps(0.1f),ob2=_mm512_set1_ps(0.05f);
    const __m512 ic1=_mm512_set1_ps(1.f/c1),ic2=_mm512_set1_ps(1.f/c2);
    const __m512 lrv=_mm512_set1_ps(lr),esc=_mm512_set1_ps(escala);
    const __m512 wdv=_mm512_set1_ps(wd),eps=_mm512_set1_ps(1e-8f);
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<n;i+=16){
      __m512 gv=_mm512_mul_ps(_mm512_loadu_ps(g+i),esc);
      __m512 mv=_mm512_fmadd_ps(ob1,gv,_mm512_mul_ps(b1,_mm512_loadu_ps(m+i)));
      __m512 vv=_mm512_fmadd_ps(ob2,_mm512_mul_ps(gv,gv),_mm512_mul_ps(b2,_mm512_loadu_ps(v+i)));
      _mm512_storeu_ps(m+i,mv); _mm512_storeu_ps(v+i,vv);
      __m512 mh=_mm512_mul_ps(mv,ic1);
      __m512 vh=_mm512_add_ps(_mm512_mul_ps(vv,ic2),eps);
      // rsqrt14 + 1 Newton: erro ~1e-6 rel, suficiente p/ Adam
      __m512 r=_mm512_rsqrt14_ps(vh);
      r=_mm512_mul_ps(r,_mm512_fnmadd_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f),vh),
                       _mm512_mul_ps(r,r),_mm512_set1_ps(1.5f)));
      __m512 upd=_mm512_fmadd_ps(wdv,_mm512_loadu_ps(p+i),_mm512_mul_ps(mh,r));
      _mm512_storeu_ps(p+i,_mm512_fnmadd_ps(lrv,upd,_mm512_loadu_ps(p+i)));
      _mm512_storeu_ps(g+i,_mm512_setzero_ps());
    }
  }
  void step(float lr,float escala){
    t++; float c1=1-powf(0.9f,t),c2=1-powf(0.95f,t);
    bool vec=(calibrated_path()!=Path::SCALAR)&&cpu_avx512fma();
    for(auto&it:items){
      size_t n=it.m.size();
      if(vec && n%16==0){ step_vec(it.p,it.g,it.m.data(),it.v.data(),n,lr,escala,it.wd,c1,c2); continue; }
      #pragma omp parallel for schedule(static)
      for(size_t i=0;i<n;i++){
        float g=it.g[i]*escala;
        it.m[i]=0.9f*it.m[i]+0.1f*g;
        it.v[i]=0.95f*it.v[i]+0.05f*g*g;
        float mh=it.m[i]/c1, vh=it.v[i]/c2;
        it.p[i]-=lr*(mh/(sqrtf(vh)+1e-8f)+it.wd*it.p[i]);
        it.g[i]=0;
      }
    }
  }
};

// Gradcheck FD: LN backward fundido + atencao fwd/bwd layout separado.
static int gradcheck(){
  mt19937 r2(7); normal_distribution<float> nd(0,1);
  // LN: M=8 linhas
  {
    int m=8; vector<float> x(m*D),dy(m*D),g(D),b(D),mean(m),rstd(m),y(m*D),res(m*D);
    for(auto&v:x)v=nd(r2); for(auto&v:dy)v=nd(r2)*0.1f;
    for(int j=0;j<D;j++){g[j]=1+0.1f*nd(r2);b[j]=0.1f*nd(r2);}
    vector<float> zero(m*D,0);
    fused_add_ln_384_stats(x.data(),zero.data(),res.data(),y.data(),nullptr,
        g.data(),b.data(),mean.data(),rstd.data(),m,1e-5f);
    vector<float> dx(m*D),dg(D),db(D);
    ln_bwd_fused_384(res.data(),dy.data(),g.data(),mean.data(),rstd.data(),
        dx.data(),dg.data(),db.data(),m);
    auto loss=[&]{ double s=0; for(size_t i=0;i<y.size();i++)s+=(double)y[i]*dy[i]; return s; };
    double maxerr=0; float eps=1e-3f;
    for(int idx:{0,17,100,383,555,1000,2000,3071}){
      float orig=x[idx];
      x[idx]=orig+eps;
      fused_add_ln_384_stats(x.data(),zero.data(),res.data(),y.data(),nullptr,g.data(),b.data(),mean.data(),rstd.data(),m,1e-5f);
      double lp=loss();
      x[idx]=orig-eps;
      fused_add_ln_384_stats(x.data(),zero.data(),res.data(),y.data(),nullptr,g.data(),b.data(),mean.data(),rstd.data(),m,1e-5f);
      double lm=loss(); x[idx]=orig;
      double fd=(lp-lm)/(2*eps);
      maxerr=max(maxerr,fabs(fd-dx[idx])/(1+fabs(fd)));
    }
    printf("gradcheck LN dx maxerr_rel=%.2e %s\n",maxerr,maxerr<2e-3?"OK":"FALHA");
    if(maxerr>=2e-3)return 1;
  }
  // Atencao layout separado B=1 H=2
  {
    AttnLayout a; a.B=1;a.H=2;a.T=T;a.dh=DH;
    a.bstride_qkv=a.H*T*DH; a.hstride_qkv=T*DH; a.srow_qkv=DH;
    a.off_q=0; a.off_k=a.H*T*DH; a.off_v=2*a.H*T*DH;
    a.bstride_o=a.H*T*DH; a.hstride_o=T*DH; a.srow_o=DH;
    size_t nq=(size_t)3*a.H*T*DH, no=(size_t)a.H*T*DH;
    vector<float> qkv(nq),O(no),dO(no),L(a.H*T),dqkv(nq);
    for(auto&v:qkv)v=nd(r2)*0.5f; for(auto&v:dO)v=nd(r2)*0.1f;
    attn_fwd_layout(qkv.data(),O.data(),L.data(),a);
    attn_bwd_layout(qkv.data(),O.data(),dO.data(),L.data(),dqkv.data(),a);
    auto loss=[&]{ double s=0; for(size_t i=0;i<no;i++)s+=(double)O[i]*dO[i]; return s; };
    double maxerr=0; float eps=1e-3f;
    for(size_t idx:{(size_t)0,(size_t)63,(size_t)1000,(size_t)8192,(size_t)9000,(size_t)16384,(size_t)20000,(size_t)32767}){
      float orig=qkv[idx];
      qkv[idx]=orig+eps; attn_fwd_layout(qkv.data(),O.data(),L.data(),a); double lp=loss();
      qkv[idx]=orig-eps; attn_fwd_layout(qkv.data(),O.data(),L.data(),a); double lm=loss();
      qkv[idx]=orig;
      double fd=(lp-lm)/(2*eps);
      maxerr=max(maxerr,fabs(fd-dqkv[idx])/(1+fabs(fd)));
    }
    printf("gradcheck attn dQKV maxerr_rel=%.2e %s\n",maxerr,maxerr<5e-3?"OK":"FALHA");
    if(maxerr>=5e-3)return 1;
  }
  // Familia dW combinada vs base: equivalencia numerica forma real
  {
    Buf buf;
    vector<float> gel(M*FF),dres(M*D),x(M*D),dup(M*FF);
    for(auto&v:gel)v=nd(r2)*0.1f; for(auto&v:dres)v=nd(r2)*0.1f;
    for(auto&v:x)v=nd(r2)*0.1f; for(auto&v:dup)v=nd(r2)*0.1f;
    vector<float> c1(FF*D),c2(FF*D),g1(D*FF),g2(D*FF);
    auto rms=[&](const vector<float>&a,const vector<float>&b){
      double num=0,den=0; for(size_t i=0;i<a.size();i++){double d=a[i]-b[i];num+=d*d;den+=(double)b[i]*b[i];}
      return sqrt(num/max(den,1e-30)); };
    DW_COMB=false; dw_gemm(gel.data(),dres.data(),c1.data(),FF,D,buf,0);
                   dw_gemm(x.data(),dup.data(),g1.data(),D,FF,buf,1);
    DW_COMB=true;  dw_gemm(gel.data(),dres.data(),c2.data(),FF,D,buf,0);
                   dw_gemm(x.data(),dup.data(),g2.data(),D,FF,buf,1);
    // pack tiled bytes identicos ao pack baseline
    vector<uint32_t> pa((size_t)D*(M/2)),pb((size_t)D*(M/2));
    packA_bf16_tA_vec(x.data(),pa.data(),D,M,D);
    packA_tA_tiled(x.data(),pb.data(),D,M,D,16);
    bool pack_eq=(pa==pb);
    double r0=rms(c2,c1), r1=rms(g2,g1);
    printf("gradcheck dW comb vs base: gwdown rms=%.2e%% gwup rms=%.2e%% pack_bytes_eq=%s %s\n",
      r0*100,r1*100,pack_eq?"sim":"NAO",(r0<5e-3&&r1<5e-3&&pack_eq)?"OK":"FALHA");
    if(!(r0<5e-3&&r1<5e-3&&pack_eq))return 1;
  }
  // MoE top2 fwd/bwd FD (usar FORJA_FORCE=fp32: BF16 quantiza o FD)
  {
    MOE_K=2; Bloco bl; Buf buf; buf_init_moe(buf);
    for(auto&v:buf.x2)v=nd(r2)*0.5f;
    vector<float> dres((size_t)M*D); for(auto&v:dres)v=nd(r2)*0.1f;
    auto loss=[&]{ moe_fwd(bl,buf); double sm=0;
      for(size_t i=0;i<buf.down.size();i++)sm+=(double)buf.down[i]*dres[i]; return sm; };
    loss(); moe_bwd(bl,buf,dres.data());
    struct Alvo{float* p; float g; const char* nome;};
    vector<Alvo> alvos={{&bl.w1[12345],bl.gw1[12345],"gw1"},
      {&bl.w2[54321],bl.gw2[54321],"gw2"},
      {&bl.wr[100],bl.gwr[100],"gwr"},
      {&bl.wsh1[999],bl.gwsh1[999],"gwsh1"},
      {&buf.x2[777],buf.dx2[777],"dx2"}};
    double maxerr=0; float eps=1e-3f;
    for(auto&a:alvos){ float orig=*a.p;
      *a.p=orig+eps; double lp=loss();
      *a.p=orig-eps; double lm=loss(); *a.p=orig;
      double fd=(lp-lm)/(2*eps);
      double err=fabs(fd-a.g)/(1+fabs(fd)); maxerr=max(maxerr,err);
      printf("gradcheck MoE %s fd=%.5f analitico=%.5f err=%.2e\n",a.nome,fd,a.g,err); }
    printf("gradcheck MoE top2 maxerr_rel=%.2e %s contagens=[%d %d %d %d]\n",
      maxerr,maxerr<5e-3?"OK":"FALHA",buf.mcont[0],buf.mcont[1],buf.mcont[2],buf.mcont[3]);
    MOE_K=0;
    if(maxerr>=5e-3)return 1;
  }
  // Engram fwd/bwd FD
  {
    vector<int> tok(M); for(int i=0;i<M;i++)tok[i]=(i*7+3)%VOC;
    TOK_PTR=tok.data(); Engram eng;
    vector<float> h0((size_t)M*D),dres((size_t)M*D);
    for(auto&v:h0)v=nd(r2)*0.5f; for(auto&v:dres)v=nd(r2)*0.1f;
    vector<float> res;
    auto loss=[&]{ res=h0; eng.fwd(res.data()); double sm=0;
      for(size_t i=0;i<res.size();i++)sm+=(double)res[i]*dres[i]; return sm; };
    loss(); vector<float> dr=dres; eng.bwd(dr);
    struct Alvo{float* p; float g; const char* nome;};
    vector<Alvo> alvos={{&eng.W[1234],eng.gW[1234],"gW"},
      {&eng.tab[1][(size_t)eng.ids[5*ENG_ORD+1]*ENG_DIM+3],
       eng.gtab[1][(size_t)eng.ids[5*ENG_ORD+1]*ENG_DIM+3],"gtab"},
      {&h0[999],dr[999],"dh"}};
    double maxerr=0; float eps=1e-3f;
    for(auto&a:alvos){ float orig=*a.p;
      *a.p=orig+eps; double lp=loss();
      *a.p=orig-eps; double lm=loss(); *a.p=orig;
      double fd=(lp-lm)/(2*eps);
      double err=fabs(fd-a.g)/(1+fabs(fd)); maxerr=max(maxerr,err);
      printf("gradcheck Engram %s fd=%.5f analitico=%.5f err=%.2e\n",a.nome,fd,a.g,err); }
    printf("gradcheck Engram maxerr_rel=%.2e %s\n",maxerr,maxerr<5e-3?"OK":"FALHA");
    if(maxerr>=5e-3)return 1;
  }
  printf("gradcheck OK\n");
  return 0;
}

int main(int argc,char**argv){
  string modo=argc>1?argv[1]:"bench";
  if(modo=="gradcheck") return gradcheck();
  int L=(modo=="treinar")?2:12;
  if(const char* e=getenv("FORJA_L")) L=atoi(e);
  int passos=(modo=="treinar")?60:(modo=="ab")?28:12;
  if(const char* e=getenv("FORJA_PASSOS")) passos=atoi(e);
  int ab_warmup=4;
  if(const char* e=getenv("FORJA_AB_WARMUP")) ab_warmup=atoi(e);
  bool verbose=getenv("FORJA_VERBOSE")!=nullptr;
  if(const char* e=getenv("FORJA_DW")) DW_COMB=string(e)!="base";
  if(const char* e=getenv("FORJA_MOE")) MOE_K=!strcmp(e,"top1")?1:!strcmp(e,"top2")?2:0;
  ENGRAM_ON=getenv("FORJA_ENGRAM")!=nullptr;
  INT8_ON=getenv("FORJA_INT8")!=nullptr;
  printf("toggles moe=%s engram=%s int8=%s\n",
    MOE_K==2?"top2":MOE_K==1?"top1":"off", ENGRAM_ON?"on":"off",
    !INT8_ON?"off":int8_ativo()?"on-vnni":"fallback-sem-vnni");
  printf("familia dW: %s\n",modo=="ab"?"A/B alternado":DW_COMB?"combinada":"base");
  auto disp=resolve_dispatch_calibrado();
  printf("dispatch=%s bf=%.0f fp=%.0f (%s) L=%d kernels_fundidos=%s threads=%d\n",
         disp.path==Path::BF16?"BF16":disp.path==Path::FP32?"FP32":"SCALAR",
         disp.bf_gf,disp.fp_gf,disp.motivo,L,
         disp.path==Path::SCALAR?"scalar":cpu_bf16_caps()?"avx512+bf16":"avx512f",
         omp_get_max_threads());
  vector<Bloco> blocos(L);
  if(ENGRAM_ON) ENGRAM=new Engram();
  vector<float> emb=rnd((size_t)VOC*D,0.02f), pos=rnd((size_t)T*D,0.02f);
  vector<float> lng=ones(D),lnb=zeros(D),whead=rnd((size_t)D*VOC,1.f/sqrtf(D));
  vector<float> gemb=zeros(emb.size()),gpos=zeros(pos.size()),glng=zeros(D),glnb=zeros(D),gwhead=zeros(whead.size());
  PesoPack phead;
  Adam adam;
  adam.reg(emb,gemb,0);adam.reg(pos,gpos,0);adam.reg(lng,glng,0);adam.reg(lnb,glnb,0);adam.reg(whead,gwhead,0.1f);
  for(auto&bl:blocos){
    adam.reg(bl.ln1g,bl.gln1g,0);adam.reg(bl.ln1b,bl.gln1b,0);
    adam.reg(bl.wqkv,bl.gwqkv,0.1f);adam.reg(bl.wo,bl.gwo,0.1f);
    adam.reg(bl.ln2g,bl.gln2g,0);adam.reg(bl.ln2b,bl.gln2b,0);
    if(MOE_K<=0){ adam.reg(bl.wup,bl.gwup,0.1f);adam.reg(bl.wdown,bl.gwdown,0.1f); }
    if(MOE_K>0){
      adam.reg(bl.wr,bl.gwr,0);adam.reg(bl.br,bl.gbr,0);
      adam.reg(bl.wsh1,bl.gwsh1,0.1f);adam.reg(bl.bsh1,bl.gbsh1,0);
      adam.reg(bl.wsh2,bl.gwsh2,0.1f);adam.reg(bl.bsh2,bl.gbsh2,0);
      adam.reg(bl.w1,bl.gw1,0.1f);adam.reg(bl.b1,bl.gb1,0);
      adam.reg(bl.w2,bl.gw2,0.1f);adam.reg(bl.b2,bl.gb2,0);
    }
  }
  if(ENGRAM){ for(int o=0;o<ENG_ORD;o++) adam.reg(ENGRAM->tab[o],ENGRAM->gtab[o],0);
    adam.reg(ENGRAM->W,ENGRAM->gW,0.1f); adam.reg(ENGRAM->wg,ENGRAM->gwg,0); }
  size_t npar=0; for(auto&it:adam.items)npar+=it.m.size();
  printf("params=%.2fM\n",npar/1e6);
  vector<int> tok(M),alvo(M);
  for(int i=0;i<M;i++){tok[i]=(i*7+3)%VOC;alvo[i]=(tok[i]+1)%VOC;}
  TOK_PTR=tok.data();
  vector<Buf> bufs(L);
  for(auto&b:bufs) buf_init_moe(b);
  vector<float> res0((size_t)M*D),xf((size_t)M*D),logits((size_t)M*VOC),dlog((size_t)M*VOC);
  vector<float> resf((size_t)M*D),dres((size_t)M*D),dxf((size_t)M*D);
  vector<float> meanf(M),rstdf(M);
  vector<double> tempos; vector<double> tempos_arm[2]; vector<double> perdas;
  map<string,double> TIM_ARM[2];
  for(int passo=0;passo<passos;passo++){
    if(modo=="ab") DW_COMB=((passo%2==1)!=bool(getenv("FORJA_AB_REV"))); // ABAB ou BABA
    if(modo=="ab"&&passo==ab_warmup){ memset(DW_T,0,sizeof(DW_T)); memset(DW_N,0,sizeof(DW_N)); }
    map<string,double> tim_antes=TIM;
    auto t0=chrono::high_resolution_clock::now();
    for(auto&bl:blocos)bl.refresh_packs();
    if(getenv("FORJA_PREPACK"))phead.refresh(whead.data(),D,VOC);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<M;i++)for(int j=0;j<D;j++)
      res0[(size_t)i*D+j]=emb[(size_t)tok[i]*D+j]+pos[(size_t)(i%T)*D+j];
    const float* res=res0.data();
    for(int l=0;l<L;l++){ bloco_fwd(blocos[l],bufs[l],res);
      if(ENGRAM && l==1){ Timer _te("engram_fwd"); ENGRAM->fwd(bufs[l].res3.data()); }
      res=bufs[l].res3.data(); }
    fused_add_ln_384_stats(res,zeroM.data(),resf.data(),xf.data(),nullptr,
        lng.data(),lnb.data(),meanf.data(),rstdf.data(),M,1e-5f);
    gemm_fwd(xf.data(),whead.data(),logits.data(),M,VOC,D,nullptr,phead.fwd());
    double loss=0;
    #pragma omp parallel for reduction(+:loss) schedule(static)
    for(int i=0;i<M;i++){
      float* lg=&logits[(size_t)i*VOC]; float mx=*max_element(lg,lg+VOC);
      double s=0; for(int j=0;j<VOC;j++)s+=exp(lg[j]-mx);
      loss+=-(lg[alvo[i]]-mx-log(s));
      float* dl=&dlog[(size_t)i*VOC];
      for(int j=0;j<VOC;j++)dl[j]=(float)(exp(lg[j]-mx)/s)/M;
      dl[alvo[i]]-=1.f/M;
    }
    loss/=M;
    forja_gemm2(xf.data(),dlog.data(),gwhead.data(),D,VOC,M,true,false);
    forja_gemm2(dlog.data(),whead.data(),dxf.data(),M,D,VOC,false,true,nullptr,phead.bwd());
    ln_bwd_fused_384(resf.data(),dxf.data(),lng.data(),meanf.data(),rstdf.data(),
        dres.data(),glng.data(),glnb.data(),M);
    for(int l=L-1;l>=0;l--){
      if(ENGRAM && l==1){ Timer _te("engram_bwd"); ENGRAM->bwd(dres); }
      const float* res_in=(l==0)?res0.data():bufs[l-1].res3.data();
      bufs[l].dx=dres; // copia 1.5MB/camada (acumulador)
      bloco_bwd(blocos[l],bufs[l],res_in);
      dres=bufs[l].dx;
    }
    for(int i=0;i<M;i++)for(int j=0;j<D;j++){
      gemb[(size_t)tok[i]*D+j]+=dres[(size_t)i*D+j];
      gpos[(size_t)(i%T)*D+j]+=dres[(size_t)i*D+j];
    }
    double gn; {Timer _ta("adam_clip"); gn=adam.gradnorm();
    float escala=gn>1.0?1.f/(float)gn:1.f;
    adam.step(1e-3f,escala); }
    double dt=chrono::duration<double>(chrono::high_resolution_clock::now()-t0).count();
    tempos.push_back(dt); perdas.push_back(loss);
    if(modo=="ab"){
      int arm=DW_COMB?1:0;
      if(passo>=ab_warmup){ tempos_arm[arm].push_back(dt);
        for(auto&kv:TIM)TIM_ARM[arm][kv.first]+=kv.second-tim_antes[kv.first]; }
      printf("passo %d %s loss=%.6f gradnorm=%.6f tempo=%.3fs\n",
        passo,DW_COMB?"comb":"base",loss,gn,dt);
    }else if(verbose||passo%10==0||passo==passos-1)
      printf("passo %d loss=%.6f gradnorm=%.6f tempo=%.3fs\n",passo,loss,gn,dt);
  }
  sort(tempos.begin(),tempos.end());
  double med=tempos[tempos.size()/2];
  for(auto&kv:TIM)printf("TIM %s=%.2fs (%.1fms/passo)\n",kv.first.c_str(),kv.second,kv.second/passos*1000);
  printf("MEDIANA passo=%.3fs (%.0f tok/s) L=%d\n",med,M/med,L);
  { const char* nomes[4]={"gwdown","gwup","gwo","gwqkv"};
    for(int arm=0;arm<2;arm++)for(int op=0;op<4;op++)if(DW_N[arm][op])
      printf("DW %s %-7s %.2f ms/chamada n=%ld\n",arm?"comb":"base",nomes[op],
        DW_T[arm][op]/DW_N[arm][op]*1000,DW_N[arm][op]); }
  if(modo=="ab"){
    auto mediana=[](vector<double> v){sort(v.begin(),v.end());return v[v.size()/2];};
    double mb=mediana(tempos_arm[0]), mc=mediana(tempos_arm[1]);
    vector<double> ganhos;
    for(size_t i=0;i<min(tempos_arm[0].size(),tempos_arm[1].size());i++)
      ganhos.push_back(100.0*(tempos_arm[0][i]-tempos_arm[1][i])/tempos_arm[0][i]);
    double dwb=0,dwc=0; for(int op=0;op<4;op++){dwb+=DW_T[0][op];dwc+=DW_T[1][op];}
    int npares=tempos_arm[0].size();
    printf("AB passo: base mediana=%.3fs comb mediana=%.3fs ganho_mediana=%.2f%% ganho_pareado_mediana=%.2f%% pares=%d\n",
      mb,mc,100.0*(mb-mc)/mb,mediana(ganhos),npares);
    printf("AB familia dW/passo: base=%.1fms comb=%.1fms ganho=%.2f%%\n",
      dwb/npares*1000,dwc/npares*1000,100.0*(dwb-dwc)/dwb);
    for(int arm=0;arm<2;arm++)for(auto&kv:TIM_ARM[arm])
      printf("AB TIM %s %s=%.1fms/passo\n",arm?"comb":"base",kv.first.c_str(),kv.second/npares*1000);
    printf("AB loss primeiro=%.4f ultimo=%.4f\n",perdas.front(),perdas.back());
  }
  return 0;
}
