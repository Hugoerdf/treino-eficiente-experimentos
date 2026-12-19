"""Piloto fatorial alfa x lr (preparado, nao executado).

Condicoes: alfa {0.1, -0.5, -0.75} x lr {1e-3, 2e-3}, seeds novas 78-82,
100 passos, modelo 21,4M, mesma inicializacao por seed, ordem rodada.
-0.75 entra porque tambem venceu 4/5 nas seeds 73-77 (media 2,9629,
diferenca pareada -0,0083 vs 0,1): resolve o ponto exato no mesmo piloto
em vez de deixar uma segunda corrida pendente.
lr2 exato: AdamW lr constante 2e-3, sem scheduler nem warmup,
betas 0,9/0,95, weight decay 0,1 em matrizes e 0 no resto, clip 1,0.
Controle: alfa 0,1 + lr 1e-3, resto identico.
BF16 fora deste piloto (kernel nao integrado ao treino).
"""
import copy, itertools, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

import exp0003 as base
from alfa_confirm import lote, metricas_distribuicao

PARAMS = 21_441_792
CONDICOES = list(itertools.product([0.1, -0.5, -0.75], [1e-3, 2e-3]))


def treinar(alfa, lr, seed, cfg, val, modulos, estado):
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95),
    )
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    t0 = time.time()
    for _ in range(cfg["passos"]):
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"], ger, alfa, contagens)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    dt = time.time() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    return {
        "alfa": alfa, "lr": lr, "seed": seed,
        "loss_validacao_final": round(v, 4),
        "tempo_s": round(dt, 2),
        **metricas_distribuicao(modulos["treino"], alfa, contagens),
    }


def main():
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=100)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "78"))
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    rot = seed % len(CONDICOES)
    ordem = CONDICOES[rot:] + CONDICOES[:rot]
    res = [treinar(a, lr, seed, cfg, val, modulos, estado) for a, lr in ordem]
    res.sort(key=lambda r: (r["alfa"], r["lr"]))
    Path("piloto-fatorial.json").write_text(json.dumps({
        "experimento": "PILOTO-FATORIAL-ALFA-LR",
        "cientifico": False, "seed": seed,
        "ordem_execucao": ordem, "config": cfg, "resultados": res,
    }, indent=2))
    for r in res:
        print(f"ALFA {r['alfa']} LR {r['lr']} seed={seed} "
              f"loss={r['loss_validacao_final']} tempo={r['tempo_s']}", flush=True)


if __name__ == "__main__":
    main()
