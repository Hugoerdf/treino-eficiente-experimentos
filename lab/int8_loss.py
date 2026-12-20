"""INT8 W8A8 bloco128 loss pareada (preparado 2026-12-20, nao executado).

Pergunta: fake-quant INT8 simetrico bloco128 (escala max/127 por
bloco de 128 ao longo da dimensao de contracao, por linha do
operando) em forward E backward degrada a loss face a BF16/FP32?
Stochastic rounding (SR) no backward salva o vies do RTN?

Base: microbench FORJA quant (forja-quant-2026-12-20): INT8-128
VNNI 3,0-3,9x BF16 dpbf16 nas GEMMs reais, erro rms 0,80% vs
0,24% BF16. Sem teste de loss nao se promove -- e este teste.

4 bracos por seed no mesmo job/runner, seeds 1600-1611:
  fp32       referencia
  bf16       autocast BF16 (incumbente aprovado)
  int8_rtn   fake-quant W8A8 bloco128 fwd+bwd, round-to-nearest
  int8_sr    idem, stochastic rounding no operando-gradiente do
             backward (dY em dX e dW); resto RTN
Fases: PASSOS=100 (screening) e PASSOS=600 (validacao), mesmas
seeds; prefixo identico (SR com gerador seed+300000 reiniciado,
mesma sequencia de sorteios). Gate de 100 decide lancar 600.

Cobertura: todas as GEMMs lineares (QKV, out, MLP up/down) via
forward manual do bloco, IDENTICO nos 4 bracos (so muda a
precisao do linear). Scores/softmax da atencao, LayerNorm,
embedding, cabeca de saida (amarrada), loss e otimizador FP32
(bf16: autocast como no bf16-600). Pesos mestres FP32 sempre.
Bias: gradiente exato FP32 (declarado).
Backward fake-quant: dX = fq(dY) @ fq_cols(W); dW = fq(dY^T) @
fq_cols(X)^T -- blocos de 128 sempre ao longo da contracao.
SR: q = clamp(floor(v+u), -127, 127), u~U[0,1): E[deq]=x dentro
do alcance (sem vies); RTN mata |v|<0,5 (vies em gradientes
pequenos). Escala de bloco zero -> 1 (saida zero).

HONESTIDADE TEMPO: fake-quant em PyTorch e MAIS LENTO (ops extra);
tempo de parede aqui mede overhead da simulacao, NAO velocidade
INT8. Velocidade vem do kernel FORJA VNNI ja medido + dispatch:
job regista flags CPU e caminho que o dispatch escolheria
(int8_vnni / bf16 / fp32). Sem VNNI, projecao de tempo nao vale
para essa classe (licao heterogeneidade BF16 seeds 121/126);
qualidade fake-quant e independente do hardware.
Mesma init/lotes por seed, alfa 0,1, AdamW lr 1e-3 constante,
betas 0,9/0,95, wd 0,1 matrizes/0 resto, clip 1,0. Ordem dos
bracos rodada (quadrado latino por seed%4). Erro num braco fica
registado, nao apaga os outros. Imports preguicosos: logica pura
(quant escalar, dispatch, ordem) testavel sem torch.
No repo espera exp0003.py e alfa_confirm.py em lab/.
"""
import copy, json, math, os, platform, time
from collections import Counter
from pathlib import Path

PARAMS = 21_441_792
ALFA, LR = 0.1, 1e-3
BLOCO = 128
SEEDS = list(range(1600, 1612))  # 1600-1611 novas
BRACOS = ["fp32", "bf16", "int8_rtn", "int8_sr"]
FASES = (100, 600)


# ------------------------------------------------ logica pura
def ordem_bracos(seed):
    """Quadrado latino: rotacao por seed%4 (cada braco abre 3x)."""
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def escala_bloco(valores):
    """Escala simetrica int8 do bloco: max|x|/127 (0 -> 1)."""
    m = max((abs(v) for v in valores), default=0.0)
    return m / 127.0 if m > 0 else 1.0


def quant_escalar(x, escala, u=None):
    """Dequant de um valor. u=None: RTN; u em [0,1): SR."""
    v = x / escala
    q = math.floor(v + u) if u is not None else round(v)
    q = max(-127, min(127, q))
    return q * escala


def dispatch(flags):
    """Caminho FORJA por CPU: INT8 so com VNNI (vpdpbusd);
    BF16 so com avx512_bf16; senao FP32. Nunca dequant AVX2
    (microbench: perde para FP32). Calibracao >=1,2x no arranque
    e responsabilidade da FORJA, declarada no FREEZE."""
    f = set(flags)
    if "avx512_vnni" in f or "avx_vnni" in f:
        return "int8_vnni"
    if "avx512_bf16" in f:
        return "bf16"
    return "fp32"


def flags_cpu():
    try:
        for linha in Path("/proc/cpuinfo").read_text().splitlines():
            if linha.startswith("flags"):
                return linha.split(":", 1)[1].split()
    except OSError:
        pass
    return []


def cpu_modelo():
    try:
        for linha in Path("/proc/cpuinfo").read_text().splitlines():
            if linha.startswith("model name"):
                return linha.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


# ------------------------------------------------ fake-quant torch
def _fq_linhas(a, sr=False, ger=None):
    """Fake-quant por linha, blocos de 128 no ultimo eixo.
    a: [..., K], K multiplo de 128."""
    import torch
    k = a.shape[-1]
    assert k % BLOCO == 0, f"K={k} nao multiplo de {BLOCO}"
    b = a.reshape(-1, k // BLOCO, BLOCO)
    escala = b.abs().amax(dim=2, keepdim=True) / 127.0
    escala = torch.where(escala == 0, torch.ones_like(escala), escala)
    v = b / escala
    if sr:
        q = torch.floor(v + torch.rand(v.shape, generator=ger))
    else:
        q = torch.round(v)
    q = q.clamp(-127, 127)
    return (q * escala).reshape(a.shape)


def _fq_colunas(a):
    """Fake-quant por coluna, blocos de 128 no eixo 0 (contracao
    quando o operando entra transposto: W em dX, X em dW)."""
    return _fq_linhas(a.T.contiguous()).T


class _LinearFQ:
    """Linear com fake-quant W8A8 bloco128 fwd+bwd (autograd
    manual via Function criada por chamada com o modo SR)."""

    @staticmethod
    def aplicar(x, peso, bias, sr, ger):
        import torch

        class F(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, peso, bias):
                ctx.save_for_backward(x, peso)
                ctx.tem_bias = bias is not None
                y = _fq_linhas(x.reshape(-1, x.shape[-1])) @ _fq_linhas(peso).T
                y = y.reshape(*x.shape[:-1], peso.shape[0])
                if bias is not None:
                    y = y + bias
                return y

            @staticmethod
            def backward(ctx, dy):
                x, peso = ctx.saved_tensors
                dy2 = dy.reshape(-1, dy.shape[-1])
                # dX: contracao N; SR no gradiente, RTN em W
                dx = _fq_linhas(dy2, sr=sr, ger=ger) @ _fq_colunas(peso)
                # dW: contracao M; SR em dY^T, RTN em X
                x2 = x.reshape(-1, x.shape[-1])
                dw = _fq_linhas(dy2.T.contiguous(), sr=sr, ger=ger) @ _fq_colunas(x2).T
                db = dy2.sum(0) if ctx.tem_bias else None
                return dx.reshape(x.shape), dw, db

        return F.apply(x, peso, bias)


def _linear(modo, x, peso, bias, ger):
    import torch.nn.functional as Fn
    if modo == "int8_rtn":
        return _LinearFQ.aplicar(x, peso, bias, sr=False, ger=None)
    if modo == "int8_sr":
        return _LinearFQ.aplicar(x, peso, bias, sr=True, ger=ger)
    return Fn.linear(x, peso, bias)  # fp32 / bf16 (autocast fora)


def _forward(modelo, x, modo, ger):
    """Forward manual identico nos 4 bracos; so o linear muda.
    Atencao: scores/softmax FP32 (bf16 sob autocast), mascara
    causal, escala 1/sqrt(dh) -- mesma matematica do MHA base."""
    import torch
    import torch.nn.functional as Fn

    B, T = x.shape
    d = modelo.emb.embedding_dim
    cabecas = modelo.blocos[0].atn.num_heads
    dh = d // cabecas
    mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
    h = modelo.emb(x) + modelo.pos(torch.arange(T))
    for bloco in modelo.blocos:
        a = bloco.ln1(h)
        qkv = _linear(modo, a, bloco.atn.in_proj_weight, bloco.atn.in_proj_bias, ger)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, cabecas, dh).transpose(1, 2)
        k = k.view(B, T, cabecas, dh).transpose(1, 2)
        v = v.view(B, T, cabecas, dh).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(dh) + mascara, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, d)
        h = h + _linear(modo, o, bloco.atn.out_proj.weight, bloco.atn.out_proj.bias, ger)
        m = bloco.ln2(h)
        m = _linear(modo, m, bloco.mlp[0].weight, bloco.mlp[0].bias, ger)
        m = Fn.gelu(m)
        m = _linear(modo, m, bloco.mlp[2].weight, bloco.mlp[2].bias, ger)
        h = h + m
    return modelo.saida(modelo.ln_f(h))


def _avaliar(modelo, val, cfg, modo, ger):
    """Avaliacao no MESMO modo do treino (int8 avalia quantizado:
    e o modelo que seria servido); janelas fixas seed 1234."""
    import torch
    import torch.nn.functional as Fn
    import exp0003 as base

    modelo.eval()
    g = torch.Generator().manual_seed(1234)
    perdas = []
    with torch.no_grad():
        for _ in range(16):
            x, y = base.lote(val, cfg["batch"], cfg["ctx"], g)
            if modo == "bf16":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = _forward(modelo, x, modo, ger)
            else:
                logits = _forward(modelo, x, modo, ger)
            perdas.append(Fn.cross_entropy(
                logits.float().view(-1, 256), y.view(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def _treinar(braco, seed, cfg, val, modulos, estado):
    import torch
    import torch.nn.functional as Fn
    import exp0003 as base
    from alfa_confirm import lote, metricas_distribuicao

    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    ger_lotes = torch.Generator().manual_seed(seed + 100000)
    ger_sr = torch.Generator().manual_seed(seed + 300000)
    contagens = Counter()
    t0 = time.perf_counter()
    for passo in range(cfg["passos"]):
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"], ger_lotes, ALFA, contagens)
        if braco == "bf16":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = _forward(modelo, x, braco, ger_sr)
        else:
            logits = _forward(modelo, x, braco, ger_sr)
        loss = Fn.cross_entropy(logits.float().view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item()), f"loss nao finita em {braco} passo {passo}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    v = _avaliar(modelo, val, cfg, braco, ger_sr)
    return {
        "condicao": braco, "alfa": ALFA, "lr": LR, "seed": seed,
        "passos": cfg["passos"],
        "loss_validacao_final": round(v, 4),
        "tempo_parede_s": round(dt, 2),
        "nota_tempo": "fake-quant/autocast em PyTorch; NAO e velocidade do kernel",
        **metricas_distribuicao(modulos["treino"], ALFA, contagens),
    }


def _aquecer(cfg):
    """2 passos descartaveis por modo antes de cronometrar."""
    import torch
    import torch.nn.functional as Fn
    import exp0003 as base

    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    g = torch.Generator().manual_seed(999)
    x = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    y = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    ger = torch.Generator().manual_seed(998)
    for modo in BRACOS:
        for _ in range(2):
            if modo == "bf16":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = _forward(modelo, x, modo, ger)
            else:
                logits = _forward(modelo, x, modo, ger)
            loss = Fn.cross_entropy(logits.float().view(-1, 256), y.view(-1))
            modelo.zero_grad(set_to_none=True)
            loss.backward()


def main():
    import torch
    import exp0003 as base

    torch.set_num_threads(2)
    passos = int(os.environ.get("PASSOS", "100"))
    assert passos in FASES, f"PASSOS {passos} fora de {FASES}"
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=passos)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "1600"))
    assert seed in SEEDS, f"seed {seed} fora de 1600-1611"
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    ordem = ordem_bracos(seed)
    flags = flags_cpu()
    _aquecer(cfg)
    res = []
    for braco in ordem:
        try:
            r = _treinar(braco, seed, cfg, val, modulos, estado)
        except Exception as e:  # erro num braco nao apaga os outros
            r = {"condicao": braco, "alfa": ALFA, "lr": LR, "seed": seed,
                 "passos": passos, "erro": f"{type(e).__name__}: {e}"}
        res.append(r)
    res.sort(key=lambda r: r["condicao"])
    Path("int8-loss.json").write_text(json.dumps({
        "experimento": "INT8-W8A8-BLOCO128-LOSS",
        "cientifico": False, "seed": seed, "passos": passos,
        "ordem_execucao": ordem, "config": cfg, "bloco": BLOCO,
        "threads": torch.get_num_threads(),
        "cpu": cpu_modelo(),
        "flags_relevantes": [f for f in flags if f in
                             ("avx512_vnni", "avx_vnni", "avx512_bf16", "avx512f", "avx2")],
        "dispatch": dispatch(flags),
        "torch": torch.__version__,
        "corpus_hash_global": corpus["hash_global"],
        "resultados": res,
    }, indent=2))
    for r in res:
        if "erro" in r:
            print(f"COND {r['condicao']} seed={seed} passos={passos} ERRO {r['erro']}", flush=True)
        else:
            print(f"COND {r['condicao']} seed={seed} passos={passos} "
                  f"loss={r['loss_validacao_final']} tempo_parede={r['tempo_parede_s']}", flush=True)


if __name__ == "__main__":
    main()
