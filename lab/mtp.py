"""MTP screening (preparado 2026-12-20, nao lancado). Ver FREEZE.md.
5 bracos mesmo job: ntp, mtp2, mtp4, mtp2-lambda1, ntp-tempoeq.
Seeds 500-511, 600 passos, corpo 21,4M, alfa 0,1, lr 1e-3.
Metrica primaria: loss validacao so cabeca t+1 (= nats/byte)."""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import exp0003 as base
from alfa_confirm import lote

PARAMS = 21_441_792
ALFA, LR, PASSOS = 0.1, 1e-3, 600
SEEDS = list(range(500, 512))
BRACOS = ["ntp", "mtp2", "mtp4", "mtp2-lambda1", "ntp-tempoeq"]
K = {"ntp": 1, "mtp2": 2, "mtp4": 4, "mtp2-lambda1": 2, "ntp-tempoeq": 1}


def lambdas(braco):
    k = K[braco]
    if braco == "mtp2-lambda1":
        return [1.0] * (k - 1)
    # FREEZE: L = L_t+1 + sum_h 0.5^(h-1) L_t+h, h=2..k
    # i=0 -> horizonte2 -> peso 0.5 (NAO 1.0; 1.0 e o braco lambda1)
    return [0.5 ** (i + 1) for i in range(k - 1)]


def janela(k, ctx):
    """Bytes pedidos ao lote: entrada ctx + alvos deslocados.
    K=1 precisa ctx+1 (alvo t+1 da ultima posicao); ctx+k-1 dava
    alvo com ctx-1 por sequencia -> 1016 vs 1024 logits (run 50664453269)."""
    return max(ctx + 1, ctx + k - 1)


def custo_extra(k, d=384, vocab=256, corpo=PARAMS):
    cab = (k - 1) * (d * vocab + 2 * d)
    return {"params_extra": cab, "frac_params": cab / corpo,
            "frac_flops": (k - 1) * d * vocab / corpo}


class Cabecas(nn.Module):
    def __init__(self, d, vocab, k):
        super().__init__()
        self.extras = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, vocab, bias=False))
            for _ in range(k - 1))

    def forward(self, h):
        return [m(h) for m in self.extras]


def tronco(modelo, x):
    T = x.size(1)
    mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
    h = modelo.emb(x) + modelo.pos(torch.arange(T))
    for bloco in modelo.blocos:
        h = bloco(h, mascara)
    return modelo.ln_f(h)


def treinar(braco, seed, cfg, val, modulos, estado, orcamento_s=None):
    k = K[braco]
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    torch.manual_seed(seed + 777)  # cabecas: mesma init entre bracos k>=2
    cabecas = Cabecas(cfg["d"], 256, k)
    params = list(modelo.parameters()) + list(cabecas.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens, lam = Counter(), lambdas(braco)
    perdas_h = [0.0] * k
    passo, t0 = 0, time.perf_counter()
    while True:
        if orcamento_s is None and passo >= PASSOS:
            break
        if orcamento_s is not None and passo >= 1 and \
                time.perf_counter() - t0 >= orcamento_s:
            break
        # janela estendida: ctx+k-1 bytes, entrada ctx, alvos deslocados
        x, y1 = lote(modulos["treino"], cfg["batch"], janela(k, cfg["ctx"]),
                     ger, ALFA, contagens)
        entrada = x[:, :cfg["ctx"]]
        h = tronco(modelo, entrada)
        logits1 = modelo.saida(h)
        alvo1 = x[:, 1:cfg["ctx"] + 1]
        assert alvo1.shape == entrada.shape, (braco, alvo1.shape, entrada.shape)
        loss = F.cross_entropy(logits1.reshape(-1, 256), alvo1.reshape(-1))
        perdas_h[0] += loss.item()
        for i, lg in enumerate(cabecas(h)):
            alvo = x[:, 2 + i:cfg["ctx"] + 2 + i]
            li = F.cross_entropy(lg[:, :cfg["ctx"] - 1 - i].reshape(-1, 256),
                                 alvo[:, :cfg["ctx"] - 1 - i].reshape(-1))
            perdas_h[i + 1] += li.item()
            loss = loss + lam[i] * li
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        passo += 1
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    return {"condicao": braco, "seed": seed, "k": k, "passos": passo,
            "loss_validacao_t1": round(v, 4), "tempo_s": round(dt, 2),
            "loss_treino_por_horizonte": [round(p / max(passo, 1), 4)
                                          for p in perdas_h],
            **custo_extra(k)}


def main():
    torch.set_num_threads(2)
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "500"))
    assert seed in SEEDS, f"seed {seed} fora de 500-511"
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    fixos = BRACOS[:-1]
    rot = seed % len(fixos)
    ordem = fixos[rot:] + fixos[:rot]
    res, tempos = [], {}
    for braco in ordem:
        try:
            r = treinar(braco, seed, cfg, val, modulos, estado)
        except Exception as e:
            r = {"condicao": braco, "seed": seed, "erro": f"{type(e).__name__}: {e}"}
        res.append(r)
        if "tempo_s" in r:
            tempos[braco] = r["tempo_s"]
    try:
        res.append(treinar("ntp-tempoeq", seed, cfg, val, modulos, estado,
                           orcamento_s=tempos["mtp4"]))
    except Exception as e:
        res.append({"condicao": "ntp-tempoeq", "seed": seed,
                    "erro": f"{type(e).__name__}: {e}"})
    Path("mtp.json").write_text(json.dumps(
        {"experimento": "MTP-SCREENING", "seed": seed, "ordem": ordem,
         "config": cfg, "corpus_hash_global": corpus["hash_global"],
         "resultados": res}, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss_t1={r['loss_validacao_t1']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
