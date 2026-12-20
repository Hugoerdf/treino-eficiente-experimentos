"""BF16 validacao 600 passos (preparado 2026-12-20, nao executado).

Decisao do hugi + desenho do ChatGPT apos o screening de 100 passos
(seeds 83-87: speedup 2,14x, loss +0,0134 zona de decisao).
12 seeds novas 120-131, 3 bracos por seed no mesmo job/runner:
  fp32_600        FP32, 600 passos
  bf16_600        autocast BF16, 600 passos
  bf16_tempoeq    autocast BF16 ate ao orcamento de tempo do
                  fp32_600 da mesma seed (para em fronteira de
                  passo quando elapsed >= orcamento; regista
                  passos completados, tempo real e overshoot)
Ordem: fp32/bf16-600 rodada equilibrada por seed (par fp32
primeiro, impar bf16 primeiro: 6/6); tempoeq SEMPRE por ultimo,
declarado, porque precisa do orcamento medido do fp32 da seed.
Mesma inicializacao e mesma sequencia de lotes por seed nos 3
bracos (gerador seed+100000 reiniciado por braco; tempoeq consome
o prefixo identico de 600 lotes e continua a mesma sequencia).
alfa 0,1, AdamW lr constante 1e-3, betas 0,9/0,95, weight decay
0,1 em matrizes e 0 no resto, clip 1,0. Pesos mestres, otimizador,
loss (logits .float()) e avaliacao em FP32. Aquecimento de 2
passos descartaveis em cada precisao antes de cronometrar.
Tempos perf_counter incluem amostragem de lotes em Python (igual
nos bracos). Erro/NaN num braco fica registado e nao apaga os
outros; se fp32 falhar, tempoeq nao corre (sem orcamento) e isso
fica registado como erro proprio.
HONESTIDADE: mede autocast do PyTorch, NAO o kernel FORJA.
Gates pre-registados em FREEZE.md / analisar_bf16_600.py.
Imports de torch/exp0003 preguicosos: logica pura testavel sem
torch (test_bf16_600.py). No repo espera exp0003.py e
alfa_confirm.py em lab/.
"""
import copy, json, math, os, platform, time
from collections import Counter
from pathlib import Path

PARAMS = 21_441_792
ALFA, LR = 0.1, 1e-3
PASSOS = 600
SEEDS = list(range(120, 132))  # 120-131 novas
BRACOS_600 = ["fp32_600", "bf16_600"]
BRACO_TEMPOEQ = "bf16_tempoeq"


def ordem_bracos(seed):
    """fp32/bf16-600 equilibrados (6/6); tempoeq sempre ultimo."""
    primeiros = BRACOS_600 if seed % 2 == 0 else BRACOS_600[::-1]
    return primeiros + [BRACO_TEMPOEQ]


def deve_continuar(elapsed_s, orcamento_s, passos_feitos):
    """Tempoeq: continua enquanto elapsed < orcamento.

    Para em fronteira de passo: o passo em curso completa-se, logo
    o tempo real pode exceder o orcamento por menos de 1 passo
    (overshoot registado). Pelo menos 1 passo sempre.
    """
    if passos_feitos == 0:
        return True
    return elapsed_s < orcamento_s


def _treinar(braco, seed, cfg, val, modulos, estado, orcamento_s=None):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    from alfa_confirm import lote, metricas_distribuicao

    bf16 = braco.startswith("bf16")
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95),
    )
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    passos = 0
    t0 = time.perf_counter()
    while True:
        if orcamento_s is None:
            if passos >= cfg["passos"]:
                break
        elif not deve_continuar(time.perf_counter() - t0, orcamento_s, passos):
            break
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"], ger, ALFA, contagens)
        if bf16:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = modelo(x)
        else:
            logits = modelo(x)
        loss = F.cross_entropy(logits.float().view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item()), f"loss nao finita em {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        passos += 1
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    res = {
        "condicao": braco, "alfa": ALFA, "lr": LR, "seed": seed,
        "passos_completados": passos,
        "loss_validacao_final": round(v, 4),
        "tempo_s": round(dt, 2),
        **metricas_distribuicao(modulos["treino"], ALFA, contagens),
    }
    if orcamento_s is not None:
        res["orcamento_s"] = round(orcamento_s, 2)
        res["overshoot_s"] = round(dt - orcamento_s, 2)
    return res


def _aquecer(cfg):
    """2 passos descartaveis em cada precisao antes de cronometrar."""
    import torch
    import torch.nn.functional as F
    import exp0003 as base

    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    g = torch.Generator().manual_seed(999)
    x = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    y = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    for bf16 in (False, True):
        for _ in range(2):
            if bf16:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = modelo(x)
            else:
                logits = modelo(x)
            loss = F.cross_entropy(logits.float().view(-1, 256), y.view(-1))
            modelo.zero_grad(set_to_none=True)
            loss.backward()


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
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=PASSOS)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "120"))
    assert seed in SEEDS, f"seed {seed} fora de 120-131"
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    ordem = ordem_bracos(seed)
    _aquecer(cfg)
    res, por_braco = [], {}
    for braco in ordem:
        orcamento = None
        if braco == BRACO_TEMPOEQ:
            fp = por_braco.get("fp32_600", {})
            if "tempo_s" not in fp:
                r = {"condicao": braco, "alfa": ALFA, "lr": LR, "seed": seed,
                     "erro": "sem orcamento: fp32_600 falhou nesta seed"}
                res.append(r); por_braco[braco] = r
                continue
            orcamento = fp["tempo_s"]
        try:
            r = _treinar(braco, seed, cfg, val, modulos, estado, orcamento)
        except Exception as e:  # erro num braco nao apaga os outros
            r = {"condicao": braco, "alfa": ALFA, "lr": LR, "seed": seed,
                 "erro": f"{type(e).__name__}: {e}"}
        res.append(r); por_braco[braco] = r
    res.sort(key=lambda r: r["condicao"])
    Path("bf16-600.json").write_text(json.dumps({
        "experimento": "BF16-VALIDACAO-600",
        "cientifico": False, "seed": seed,
        "ordem_execucao": ordem, "config": cfg,
        "threads": torch.get_num_threads(),
        "cpu": cpu_modelo(),
        "torch": torch.__version__,
        "corpus_hash_global": corpus["hash_global"],
        "resultados": res,
    }, indent=2))
    for r in res:
        if "erro" in r:
            print(f"COND {r['condicao']} seed={seed} ERRO {r['erro']}", flush=True)
        else:
            print(f"COND {r['condicao']} seed={seed} passos={r['passos_completados']} "
                  f"loss={r['loss_validacao_final']} tempo={r['tempo_s']}", flush=True)


if __name__ == "__main__":
    main()
