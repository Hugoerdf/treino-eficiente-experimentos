"""Confirmacao do alfa negativo: grade refinada em seeds novas (73-77).

Mesma configuracao do alfa_neg.py (21,4M, 100 passos, batch 8, ctx 128,
AdamW lr 1e-3, mesma inicializacao por seed, mesmo gerador de amostragem)
para os resultados serem comparaveis. Acrescenta metricas de cobertura:
entropia da distribuicao de amostragem, modulos efetivos, concentracao
esperada e realizada, e modulos distintos efetivamente amostrados.
A ordem dos alfas roda por seed para nao favorecer sempre a mesma posicao.
"""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

import exp0003 as base

PARAMS = 21_441_792
ALFAS = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.1]


def probabilidades(modulos, alfa):
    nomes = sorted(modulos)
    p = torch.tensor([len(modulos[m]) ** alfa for m in nomes], dtype=torch.double)
    return nomes, p / p.sum()


def metricas_distribuicao(modulos, alfa, contagens):
    nomes, p = probabilidades(modulos, alfa)
    entropia = float(-(p * p.log()).sum())
    total = sum(contagens.values()) or 1
    realizadas = sorted(contagens.values(), reverse=True)
    return {
        "entropia_nats": round(entropia, 4),
        "modulos_efetivos": round(math.exp(entropia), 2),
        "top10_esperado": round(float(p.sort(descending=True).values[:10].sum()), 4),
        "top10_realizado": round(sum(realizadas[:10]) / total, 4),
        "modulos_distintos_amostrados": len(contagens),
        "modulos_treino": len(nomes),
        "sequencias_amostradas": total,
    }


def lote(modulos, batch, ctx, ger, alfa, contagens):
    nomes, p = probabilidades(modulos, alfa)
    esc = torch.multinomial(p, batch, replacement=True, generator=ger)
    xs, ys = [], []
    for i in esc.tolist():
        contagens[nomes[i]] += 1
        d = modulos[nomes[i]]
        j = int(torch.randint(len(d) - ctx - 1, (1,), generator=ger))
        xs.append(d[j:j + ctx])
        ys.append(d[j + 1:j + ctx + 1])
    return torch.stack(xs), torch.stack(ys)


def treinar(alfa, seed, cfg, val, modulos, estado):
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95),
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
        "alfa": alfa,
        "seed": seed,
        "loss_validacao_final": round(v, 4),
        "tempo_s": round(dt, 2),
        **metricas_distribuicao(modulos["treino"], alfa, contagens),
    }


def main():
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=100)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "73"))
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    rot = seed % len(ALFAS)
    ordem = ALFAS[rot:] + ALFAS[:rot]
    res = [treinar(a, seed, cfg, val, modulos, estado) for a in ordem]
    res.sort(key=lambda r: r["alfa"])
    Path("alfa-confirm.json").write_text(json.dumps({
        "experimento": "ALFA-NEG-CONFIRMACAO",
        "cientifico": False,
        "seed": seed,
        "ordem_execucao": ordem,
        "config": cfg,
        "resultados": res,
    }, indent=2))
    for r in res:
        print(f"ALFA {r['alfa']} seed={seed} loss={r['loss_validacao_final']} "
              f"tempo={r['tempo_s']} modulos_efetivos={r['modulos_efetivos']}", flush=True)


if __name__ == "__main__":
    main()
