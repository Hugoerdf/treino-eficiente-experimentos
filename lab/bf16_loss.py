"""BF16 loss test (preparado 2026-12-20, nao executado).

Pergunta: treinar em BF16 degrada a loss? E o autocast do PyTorch
acelera neste runner?
Condicoes pareadas, seeds novas 83-87, 100 passos, modelo 21,4M,
alfa 0,1 (referencia), AdamW lr constante 1e-3, betas 0,9/0,95,
weight decay 0,1 em matrizes e 0 no resto, clip 1,0.
Mesma inicializacao e mesmos lotes por seed nas duas condicoes;
ordem rodada por seed para nao favorecer quem roda primeiro.
BF16 = torch.autocast(cpu, bfloat16): pesos mestres e otimizador
em FP32, logits convertidos para FP32 antes da cross-entropy
(loss em FP32, como combinado com o ChatGPT), avaliacao em FP32.
HONESTIDADE: isto mede precisao/loss e velocidade do autocast do
PyTorch. NAO mede o kernel FORJA dentro do treino (ainda nao
integrado); a prova do kernel e a do runner, separada.
Criterio pre-registrado (medias das 5 seeds): BF16 avanca para
validacao de 600 passos se loss media <= FP32 + 0,01 E tempo
medio <= FP32. Loss pior que +0,02 ou mais lento = matar a lane
autocast (lane FORJA continua). Entre +0,01 e +0,02 com tempo
ok = zona de decisao, nao avanca nem mata automaticamente.
Erro/NaN numa condicao fica registado no JSON e conta como
falha dessa condicao, sem apagar o resultado da outra.
"""
import copy, json, math, os, platform, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

import exp0003 as base
from alfa_confirm import lote, metricas_distribuicao

PARAMS = 21_441_792
ALFA, LR = 0.1, 1e-3
CONDICOES = ["fp32", "bf16"]


def treinar(condicao, seed, cfg, val, modulos, estado):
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
    t0 = time.perf_counter()
    for _ in range(cfg["passos"]):
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"], ger, ALFA, contagens)
        if condicao == "bf16":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = modelo(x)
        else:
            logits = modelo(x)
        loss = F.cross_entropy(logits.float().view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item()), f"loss nao finita em {condicao}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    return {
        "condicao": condicao, "alfa": ALFA, "lr": LR, "seed": seed,
        "loss_validacao_final": round(v, 4),
        "tempo_s": round(dt, 2),
        **metricas_distribuicao(modulos["treino"], ALFA, contagens),
    }


def aquecer(cfg):
    """2 passos descartaveis em cada precisao antes de cronometrar.

    Sem isto, a primeira condicao paga o aquecimento de kernels/
    oneDNN/autocast e o gate de tempo fica enviesado contra ela
    (a rotacao por seed e 3x bf16-primeiro, 2x fp32-primeiro).
    Modelo e gerador proprios: nao toca no estado nem nos lotes.
    """
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    g = torch.Generator().manual_seed(999)
    x = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    y = torch.randint(256, (cfg["batch"], cfg["ctx"]), generator=g)
    for condicao in CONDICOES:
        for _ in range(2):
            if condicao == "bf16":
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
    torch.set_num_threads(2)
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=100)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "83"))
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    rot = seed % len(CONDICOES)
    ordem = CONDICOES[rot:] + CONDICOES[:rot]
    aquecer(cfg)
    res = []
    for c in ordem:
        try:
            res.append(treinar(c, seed, cfg, val, modulos, estado))
        except Exception as e:  # NaN/erro nao apaga a outra condicao
            res.append({"condicao": c, "alfa": ALFA, "lr": LR, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
    res.sort(key=lambda r: r["condicao"])
    Path("bf16-loss.json").write_text(json.dumps({
        "experimento": "BF16-LOSS-AUTOCAST",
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
            print(f"COND {r['condicao']} seed={seed} "
                  f"loss={r['loss_validacao_final']} tempo={r['tempo_s']}", flush=True)


if __name__ == "__main__":
    main()
