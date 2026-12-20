"""Experiencia Verified Curriculum Factory (preparada, nao lancada).

Bracos, seeds 900-911, 600 passos, modelo 21,4M, byte-level ctx128
batch8, alfa 0,1 amostragem modulos originais, AdamW lr1e-3 constante:
  original    corpus CPython treino apenas
  enriquecido 25% das sequencias do pool sintetico verificado,
              ordem baralhada
  curriculo   mesmo pool/mistura/exposicao esperada, nivel sintetico
              maximo sobe por tercos (<=2, <=3, todos)
  sintetico   100% sintetico (diagnostico de distribuicao)
Bytes/passos equivalentes: mesmos passos/batch/ctx em todos.
Metrica primaria: loss validacao REAL (holdout nunca gerado) em
nats/byte. Secundaria: tempo ate 2,60 e tempo/passo.
Gates: enriquecido/curriculo vs original d<=-0,01, >=8/12 vitorias,
supIC95<0; curriculo vs enriquecido diff<=-0,005 mecanismo.
"""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

import exp0003 as base
import fabrica

PARAMS = 21_441_792
ALFA, LR, FRAC_SINT = 0.1, 1e-3, 0.25
BRACOS = ["original", "enriquecido", "curriculo", "sintetico"]


def pool_sintetico(n=4000, seed=20261220):
    exemplos, stats = fabrica.gerar(n, seed=seed)
    por_nivel = {}
    for e in exemplos:
        por_nivel.setdefault(e["nivel"], bytearray()).extend(
            e["codigo"].encode() + b"\n\n")
    tensores = {nv: torch.frombuffer(bytes(b), dtype=torch.uint8).long()
                for nv, b in por_nivel.items()}
    tudo = torch.cat([tensores[nv] for nv in sorted(tensores)])
    return tudo, tensores, stats


def janela(dados, ctx, ger):
    j = int(torch.randint(len(dados) - ctx - 1, (1,), generator=ger))
    return dados[j:j + ctx], dados[j + 1:j + ctx + 1]


def lote(braco, passo, passos, modulos, sint_tudo, sint_nivel, cfg, ger):
    nomes = sorted(modulos)
    pesos = torch.tensor([len(modulos[m]) ** ALFA for m in nomes],
                         dtype=torch.double)
    probs = pesos / pesos.sum()
    xs, ys = [], []
    nivel_max = 2 if passo < passos // 3 else 3 if passo < 2 * passos // 3 else 5
    for _ in range(cfg["batch"]):
        usa_sint = braco == "sintetico" or (
            braco in ("enriquecido", "curriculo")
            and float(torch.rand((), generator=ger)) < FRAC_SINT)
        if usa_sint:
            if braco == "curriculo":
                dados = torch.cat([sint_nivel[nv] for nv in sorted(sint_nivel)
                                   if nv <= nivel_max])
            else:
                dados = sint_tudo
            x, y = janela(dados, cfg["ctx"], ger)
        else:
            i = int(torch.multinomial(probs, 1, generator=ger))
            x, y = janela(modulos[nomes[i]], cfg["ctx"], ger)
        xs.append(x); ys.append(y)
    return torch.stack(xs), torch.stack(ys)


def treinar(braco, seed, cfg, val, modulos, sint_tudo, sint_nivel, estado):
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    t0 = time.perf_counter()
    for passo in range(cfg["passos"]):
        x, y = lote(braco, passo, cfg["passos"], modulos, sint_tudo,
                    sint_nivel, cfg, ger)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    return {"condicao": braco, "seed": seed,
            "loss_validacao_final": round(base.avaliar(
                modelo, val, cfg["batch"], cfg["ctx"]), 4),
            "tempo_s": round(dt, 2)}


def main():
    torch.set_num_threads(2)
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=600)
    _, val, corpus, modulos = base.carregar_corpus()
    sint_tudo, sint_nivel, stats = pool_sintetico()
    seed = int(os.environ.get("SEED", "900"))
    assert 900 <= seed <= 911
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    rot = seed % len(BRACOS)
    ordem = BRACOS[rot:] + BRACOS[:rot]
    res = []
    for b in ordem:
        try:
            res.append(treinar(b, seed, cfg, val, modulos["treino"],
                               sint_tudo, sint_nivel, estado))
        except Exception as e:
            res.append({"condicao": b, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
    Path("dados-verificaveis.json").write_text(json.dumps(
        {"experimento": "VERIFIED-CURRICULUM-FACTORY", "seed": seed,
         "ordem": ordem, "config": cfg, "frac_sintetica": FRAC_SINT,
         "pool_stats": stats, "corpus_hash": corpus["hash_global"],
         "resultados": res}, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              f"loss={r.get('loss_validacao_final')} tempo={r.get('tempo_s')}",
              flush=True)


if __name__ == "__main__":
    main()
