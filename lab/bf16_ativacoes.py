"""BF16 ativacoes persistentes (preparado 2026-12-20, NAO lancado).

Pergunta da camada, separada da integracao FORJA por ordem do
ChatGPT: depois do autocast validado a 600 passos (qualidade
forte d=-0,0116, eficiencia e=-0,214, velocidade inconclusiva
por infraestrutura), o que resta fora de BF16 no autocast atual
e quanto ganha/paga tornar as ativacoes persistentes em BF16?

Autocast atual (CPU): lineares/matmul/SDPA em BF16, mas
embedding, residual stream e LayerNorm em FP32; cada saida de
bloco BF16 promove para FP32 no add residual e cada saida de
LN FP32 e convertida para BF16 na entrada do linear seguinte.
Condicao nova `ativ`: residual stream BF16 do embedding a
ln_f, LN com entrada/saida BF16 (estatisticas internas FP32,
parametros mestres FP32), adds residuais BF16+BF16, lineares e
SDPA como no autocast, loss/eval/pesos/otimizador FP32.
Controlo numerico `round`: armazenamento FP32 mas residual
arredondado a precisao BF16 apos embedding e cada add; isola o
efeito numerico do arredondamento do efeito de velocidade.
Se ativ e round divergirem muito em loss, a diferenca esta na
implementacao (LN BF16, gradiente residual BF16), nao no
arredondamento em si.

Bracos por seed, mesmo job/runner: fp32_600 (ancora),
autocast_600 (controlo primario), ativ_600, round_600,
ativ_tempoeq (orcamento = tempo autocast_600 da mesma seed).
Ordem dos 4 bracos fixos rodada em quadrado latino por seed;
tempoeq sempre ultimo, declarado. Seeds novas 300-311, 600
passos, mesma init/lotes por seed, alfa 0,1, AdamW lr 1e-3
constante. Gates e telemetria em FREEZE.md. Imports torch
preguicosos: logica pura testavel sem torch.
HONESTIDADE: mede PyTorch CPU eager, NAO o kernel FORJA.
"""
import copy, json, math, os, platform, statistics, time
from collections import Counter
from pathlib import Path

PARAMS = 21_441_792
ALFA, LR = 0.1, 1e-3
PASSOS = 600
SEEDS = list(range(300, 312))  # 300-311 novas
BRACOS_FIXOS = ["fp32_600", "autocast_600", "ativ_600", "round_600"]
BRACO_TEMPOEQ = "ativ_tempoeq"
PASSOS_TELEMETRIA = (0, 99, 299, 599)  # indices 0-based
LIMIAR_SWAMPING = math.sqrt(2**-9 * 2**-8)  # meia ulp BF16 rel.


def ordem_bracos(seed):
    """Quadrado latino: cada braco fixo ocupa cada posicao 3x
    nas 12 seeds; tempoeq ultimo (precisa do orcamento)."""
    r = seed % len(BRACOS_FIXOS)
    return BRACOS_FIXOS[r:] + BRACOS_FIXOS[:r] + [BRACO_TEMPOEQ]


def deve_continuar(elapsed_s, orcamento_s, passos_feitos):
    if passos_feitos == 0:
        return True
    return elapsed_s < orcamento_s


# ---------------------------------------------------------- gates
def _betainc_reg(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    frente = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return frente * _betacf(a, b, x) / a
    return 1 - frente * _betacf(b, a, 1 - x) / b


def _betacf(a, b, x, itmax=200, eps=3e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    return h


def t_cdf(t, df):
    x = df / (df + t * t)
    ib = _betainc_reg(df / 2, 0.5, x)
    return 1 - 0.5 * ib if t >= 0 else 0.5 * ib


def t_quantil(p, df):
    lo, hi = -100.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def ic_unilateral95(valores):
    n = len(valores)
    media = statistics.mean(valores)
    if n < 2:
        return media, None, None, None, n
    sd = statistics.stdev(valores)
    margem = t_quantil(0.95, n - 1) * sd / math.sqrt(n)
    return media, media - margem, media + margem, sd, n


def gate_qualidade(d):
    """d = L_ativ - L_autocast, mesmos 600 passos."""
    media, inf, sup, sd, n = ic_unilateral95(d)
    if sup is None:
        v = "inconclusivo (n<2)"
    elif sup < 0.01:
        v = "forte"
    elif sup < 0.02:
        v = "condicional"
    elif inf > 0.02:
        v = "rejeicao"
    else:
        v = "inconclusivo"
    return {"media": media, "inf95": inf, "sup95": sup, "sd": sd,
            "n": n, "veredito": v}


def gate_velocidade(speedups):
    """S = T_autocast/T_ativ mesmo runner. Camada so vale a
    complexidade se geo>=1,10 e inf95>1,02; 1,03-1,10 marginal;
    <1,03 matar a via PyTorch (FORJA fundida e outra camada)."""
    logs = [math.log(s) for s in speedups]
    media, inf, sup, sd, n = ic_unilateral95(logs)
    geo = math.exp(media)
    inf_geo = math.exp(inf) if inf is not None else None
    if geo >= 1.10 and inf_geo is not None and inf_geo > 1.02:
        v = "passa"
    elif geo >= 1.03:
        v = "marginal"
    else:
        v = "nao passa"
    return {"media_geometrica": geo, "inf95": inf_geo, "n": n,
            "veredito": v}


def gate_eficiencia(e):
    """e = L_ativ_tempoeq - L_autocast_600: sup95 < 0."""
    media, inf, sup, sd, n = ic_unilateral95(e)
    v = "passa" if sup is not None and sup < 0 else "nao passa"
    return {"media": media, "inf95": inf, "sup95": sup, "sd": sd,
            "n": n, "veredito": v}


def analisar(artefactos):
    por_seed = {}
    for art in artefactos:
        for r in art["resultados"]:
            por_seed.setdefault(r["seed"], {})[r["condicao"]] = r
    d, e, speedups, gemeo, erros = [], [], [], [], []
    for seed in sorted(por_seed):
        b = por_seed[seed]
        for nome, r in b.items():
            if "erro" in r:
                erros.append((seed, nome, r["erro"]))
        ok = lambda nome: nome in b and "erro" not in b[nome]
        if ok("ativ_600") and ok("autocast_600"):
            d.append(b["ativ_600"]["loss_validacao_final"]
                     - b["autocast_600"]["loss_validacao_final"])
            speedups.append(b["autocast_600"]["tempo_s"]
                            / b["ativ_600"]["tempo_s"])
        if ok("ativ_tempoeq") and ok("autocast_600"):
            e.append(b["ativ_tempoeq"]["loss_validacao_final"]
                     - b["autocast_600"]["loss_validacao_final"])
        if ok("ativ_600") and ok("round_600"):
            gemeo.append(b["ativ_600"]["loss_validacao_final"]
                         - b["round_600"]["loss_validacao_final"])
    return {"seeds": sorted(por_seed), "erros": erros,
            "d_qualidade": d, "speedups": speedups,
            "e_eficiencia": e, "ativ_menos_round": gemeo,
            "gate_qualidade": gate_qualidade(d) if d else None,
            "gate_velocidade": gate_velocidade(speedups) if speedups else None,
            "gate_eficiencia": gate_eficiencia(e) if e else None,
            "diagnostico_gemeo": (
                "ok" if gemeo and abs(statistics.mean(gemeo)) <= 0.02
                else "investigar implementacao")}


# ---------------------------------------------------------- forward
def _forward_manual(modelo, x, modo, telemetria=None):
    """Forward bloco a bloco para ativ/round.

    ativ: residual BF16 persistente; LN entrada/saida BF16 com
    parametros FP32; lineares/SDPA sob autocast como no controlo.
    round: residual FP32 arredondado a precisao BF16 apos
    embedding e cada add; LN FP32. Numerica quase gemea de
    ativ, velocidade nao.
    telemetria: lista opcional; regista RMS/max do residual por
    bloco e, em round, fracao de updates abaixo de meia ulp.
    """
    import torch

    T = x.size(1)
    mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
    h = modelo.emb(x) + modelo.pos(torch.arange(T))
    if modo == "ativ":
        h = h.to(torch.bfloat16)
    elif modo == "round":
        h = h.to(torch.bfloat16).float()
    for i, bloco in enumerate(modelo.blocos):
        # LN fora do autocast: dtype de saida = dtype do residual,
        # sem depender da politica de LN do autocast CPU.
        q = bloco.ln1(h)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            a = bloco.atn(q, q, q, attn_mask=mascara,
                          need_weights=False)[0]
        if telemetria is not None and modo == "round":
            telemetria.append({"bloco": i, "sub": "atn",
                               "frac_swamping": float(
                                   (a.float().abs()
                                    < LIMIAR_SWAMPING * h.abs())
                                   .float().mean())})
        h = h + a
        if modo == "round":
            h = h.to(torch.bfloat16).float()
        q2 = bloco.ln2(h)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            m = bloco.mlp(q2)
        if telemetria is not None and modo == "round":
            telemetria.append({"bloco": i, "sub": "mlp",
                               "frac_swamping": float(
                                   (m.float().abs()
                                    < LIMIAR_SWAMPING * h.abs())
                                   .float().mean())})
        h = h + m
        if modo == "round":
            h = h.to(torch.bfloat16).float()
        if telemetria is not None:
            hf = h.float()
            telemetria.append({"bloco": i, "residual_rms":
                               float(hf.pow(2).mean().sqrt()),
                               "residual_max": float(hf.abs().max()),
                               "dtype": str(h.dtype)})
    hf = modelo.ln_f(h)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        return modelo.saida(hf)


def _auditar_dtypes(modelo, cfg):
    """Preflight: LN BF16 entrada + parametros FP32, residual
    BF16 de ponta a ponta, logits BF16. Falha alto, nao treina."""
    import torch
    g = torch.Generator().manual_seed(999)
    x = torch.randint(256, (2, cfg["ctx"]), generator=g)
    tel = []
    with torch.no_grad():
        logits = _forward_manual(modelo, x, "ativ", tel)
    assert logits.dtype == torch.bfloat16, f"logits {logits.dtype}"
    assert all(t["dtype"] == "torch.bfloat16" for t in tel
               if "dtype" in t), "residual nao persistiu BF16"
    return {"logits_dtype": str(logits.dtype),
            "residual_dtype": "torch.bfloat16", "blocos": len(tel)}


def _treinar(braco, seed, cfg, val, modulos, estado, orcamento_s=None):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    from alfa_confirm import lote, metricas_distribuicao

    modelo = base.Transformer(cfg["d"], cfg["camadas"],
                              cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1},
         {"params": sem, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    passos, janelas, telemetria = 0, [], {}
    grad_normas, clips, perdas = [], 0, {}
    t_janela = time.perf_counter()
    t0 = t_janela
    while True:
        if orcamento_s is None:
            if passos >= cfg["passos"]:
                break
        elif not deve_continuar(time.perf_counter() - t0,
                                orcamento_s, passos):
            break
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"],
                    ger, ALFA, contagens)
        tel = [] if passos in PASSOS_TELEMETRIA else None
        if braco in ("ativ_600", "ativ_tempoeq"):
            logits = _forward_manual(modelo, x, "ativ", tel)
        elif braco == "round_600":
            logits = _forward_manual(modelo, x, "round", tel)
        elif braco == "autocast_600":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = modelo(x)
        else:  # fp32_600
            logits = modelo(x)
        if tel:
            telemetria[str(passos)] = tel
        loss = F.cross_entropy(logits.float().view(-1, 256),
                               y.view(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        if passos % 50 == 0:
            perdas[str(passos)] = round(loss.item(), 4)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        grad_normas.append(float(gn))
        clips += 1 if float(gn) > 1.0 else 0
        opt.step()
        passos += 1
        if passos % 50 == 0:
            agora = time.perf_counter()
            janelas.append(round(agora - t_janela, 3))
            t_janela = agora
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    res = {"condicao": braco, "alfa": ALFA, "lr": LR, "seed": seed,
           "passos_completados": passos,
           "loss_validacao_final": round(v, 4),
           "tempo_s": round(dt, 2),
           "janelas_50_passos_s": janelas,
           "grad_norma_media": round(statistics.mean(grad_normas), 4),
           "grad_norma_max": round(max(grad_normas), 4),
           "fracao_clip": round(clips / passos, 4),
           "perda_treino_cada_50": perdas,
           "telemetria_residual": telemetria,
           **metricas_distribuicao(modulos["treino"], ALFA, contagens)}
    if orcamento_s is not None:
        res["orcamento_s"] = round(orcamento_s, 2)
        res["overshoot_s"] = round(dt - orcamento_s, 2)
    return res


def _aquecer(cfg):
    """2 passos descartaveis por modo antes de cronometrar."""
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    modelo = base.Transformer(cfg["d"], cfg["camadas"],
                              cfg["cabecas"], cfg["ctx"])
    g = torch.Generator().manual_seed(999)
    x = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    y = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    for braco in BRACOS_FIXOS:
        for _ in range(2):
            if braco.startswith("ativ"):
                logits = _forward_manual(modelo, x, "ativ")
            elif braco.startswith("round"):
                logits = _forward_manual(modelo, x, "round")
            elif braco.startswith("autocast"):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = modelo(x)
            else:
                logits = modelo(x)
            loss = F.cross_entropy(logits.float().view(-1, 256),
                                   y.view(-1))
            modelo.zero_grad(set_to_none=True)
            loss.backward()
    return _auditar_dtypes(modelo, cfg)


def cpu_modelo():
    try:
        for linha in Path("/proc/cpuinfo").read_text().splitlines():
            if linha.startswith("model name"):
                return linha.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8,
               passos=PASSOS)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "300"))
    assert seed in SEEDS, f"seed {seed} fora de 300-311"
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"],
                          cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    ordem = ordem_bracos(seed)
    auditoria = _aquecer(cfg)  # preflight dtypes antes de treinar
    res, por_braco = [], {}
    for braco in ordem:
        orcamento = None
        if braco == BRACO_TEMPOEQ:
            ac = por_braco.get("autocast_600", {})
            if "tempo_s" not in ac:
                r = {"condicao": braco, "seed": seed,
                     "erro": "sem orcamento: autocast_600 falhou"}
                res.append(r); por_braco[braco] = r
                continue
            orcamento = ac["tempo_s"]
        try:
            r = _treinar(braco, seed, cfg, val, modulos, estado,
                         orcamento)
        except Exception as e:
            r = {"condicao": braco, "seed": seed,
                 "erro": f"{type(e).__name__}: {e}"}
        res.append(r); por_braco[braco] = r
    res.sort(key=lambda r: r["condicao"])
    Path("bf16-ativacoes.json").write_text(json.dumps({
        "experimento": "BF16-ATIVACOES-PERSISTENTES",
        "cientifico": False, "seed": seed,
        "ordem_execucao": ordem, "config": cfg,
        "threads": torch.get_num_threads(), "cpu": cpu_modelo(),
        "torch": torch.__version__,
        "corpus_hash_global": corpus["hash_global"],
        "auditoria_dtypes": auditoria, "resultados": res}, indent=2))
    for r in res:
        if "erro" in r:
            print(f"COND {r['condicao']} seed={seed} ERRO {r['erro']}",
                  flush=True)
        else:
            print(f"COND {r['condicao']} seed={seed} "
                  f"passos={r['passos_completados']} "
                  f"loss={r['loss_validacao_final']} "
                  f"tempo={r['tempo_s']}", flush=True)


if __name__ == "__main__":
    main()
