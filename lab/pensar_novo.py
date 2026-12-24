"""Pensar novo CPU — screening (preparado 2026-12-25, NAO lancado).

Origem: ideia do hugi (2026-12-21) incluir forma nova/melhor de a
IA pensar; desenho modelo-50m-pensar-2026-12-21 sec.4-5, nunca
lancado. Screening a 21,4M antes de qualquer 50M/Kaggle (quota
GPU ~1h04 preservada; isto e CPU Actions gratis).

Bracos (5, mesmo job/runner, seeds novas 4600-4611, ordem rodada,
600 passos, batch 8, ctx 128, AdamW lr1e-3, corpus CPython
congelado via lab/exp0003.py, amostragem alfa -0,5 com batches
PRE-GERADOS por seed e partilhados entre bracos — dados identicos,
so o mecanismo muda; init emparelhada do mesmo estado base):
  BASE       Transformer d384 L12 H6 (21.441.792 params)
  RECORRENTE 8 blocos distintos, blocos do meio (2..5) executam 2x
             com os mesmos pesos = 12 execucoes, iso-compute com
             BASE, menos params: pensar duas vezes com o mesmo
             cerebro vs cerebro maior
  SCRATCHPAD 8 posicoes latentes aprendidas prefixadas (rascunho
             silencioso, sem emitir tokens); previsao so nas
             posicoes reais; custo atencao 136 vs 128 declarado
  JEPA       loss CE + 0,1 * MSE(normalizado) entre preditor MLP
             de h_t e alvo stop-grad h_{t+8} (representacao apos
             ln_f); diagnostico colapso: sd medio de h registado
  GATED      cada bloco escreve no residual com gate escalar por
             token sigmoid(Linear(h)), bias inicial 2 (~0,88):
             pensar seletivo por token

Params extra deterministas (seed+700000) apos carregar estado
base; RECORRENTE usa blocos base 0,1,4,5,6,7,8,9 (meio partilhado
vem do meio do BASE). Erro num braco nao apaga os outros.
Manifesto preflight sela corpus/bracos/seeds/hash; matriz
recalcula e aborta em mismatch.

Gates screening (analisar_pensar_novo.py, desenho 2026-12-21):
avanca max 2 com diff medio <=-0,01 vs BASE, >=8/12 vitorias,
tempo <=1,10x — OU nao-inferior diff<=+0,005 com tempo <=0,85x.
Melhor diff >-0,005 sem via eficiencia rejeita a familia.
Placebo scratchpad e confirmacao 50M ficam para a fase seguinte
se algo avancar. Screening seleciona, nao confirma.
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

PASSOS, BATCH, CTX = 600, 8, 128
D, CAMADAS, CABECAS = 384, 12, 6
SEEDS = list(range(4600, 4612))
BRACOS = ["BASE", "RECORRENTE", "SCRATCHPAD", "JEPA", "GATED"]
ELEGIVEIS = {"RECORRENTE", "SCRATCHPAD", "JEPA", "GATED"}
ALFA = -0.5
N_SCRATCH = 8
JEPA_LAMBDA, JEPA_HORIZONTE = 0.1, 8
REC_BLOCOS = [0, 1, 4, 5, 6, 7, 8, 9]   # indices no BASE
REC_MEIO = [2, 3, 4, 5]                  # posicoes que executam 2x


def params_base():
    emb = 256 * D + CTX * D
    bloco = (4 * D * D + 4 * D) + (8 * D * D + 5 * D) + 4 * D
    return emb + CAMADAS * bloco + 2 * D


def params_braco(braco):
    bloco = (4 * D * D + 4 * D) + (8 * D * D + 5 * D) + 4 * D
    base = params_base()
    if braco == "BASE":
        return base
    if braco == "RECORRENTE":
        return base - 4 * bloco
    if braco == "SCRATCHPAD":
        return base + 2 * N_SCRATCH * D  # latentes + posicoes extra
    if braco == "JEPA":
        return base + (D * D + D) + (D * D + D)  # preditor 2 lineares
    if braco == "GATED":
        return base + CAMADAS * (D + 1)
    raise ValueError(braco)


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def gerar_batches(seed, modulos_treino):
    """Batches (modulo, offset) alfa -0,5, partilhados entre bracos."""
    nomes = sorted(modulos_treino)
    tamanhos = [len(modulos_treino[m]) for m in nomes]
    w = [t ** ALFA for t in tamanhos]
    tot = sum(w)
    cum, s = [], 0.0
    for x in w:
        s += x / tot
        cum.append(s)
    cum[-1] = 1.0
    rng = random.Random(seed + 600000)
    batches = []
    for _ in range(PASSOS):
        lote = []
        for _ in range(BATCH):
            u = rng.random()
            i = next(k for k, c in enumerate(cum) if u <= c)
            j = rng.randrange(tamanhos[i] - CTX - 1)
            lote.append((nomes[i], j))
        batches.append(lote)
    return batches


def _manifesto(corpus):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "seeds": SEEDS, "alfa": ALFA, "passos": PASSOS,
           "params": {b: params_braco(b) for b in BRACOS},
           "n_scratch": N_SCRATCH, "jepa_lambda": JEPA_LAMBDA,
           "jepa_horizonte": JEPA_HORIZONTE,
           "rec_blocos": REC_BLOCOS, "rec_meio": REC_MEIO}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def preflight():
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    man = _manifesto(corpus)
    Path("pensar-novo-manifesto.json").write_text(json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def construir(braco, estado, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(256, D)
            self.pos = nn.Embedding(
                CTX + N_SCRATCH if braco == "SCRATCHPAD" else CTX, D)
            n_blocos = 8 if braco == "RECORRENTE" else CAMADAS
            self.blocos = nn.ModuleList(
                base.Bloco(D, CABECAS) for _ in range(n_blocos))
            self.ln_f = nn.LayerNorm(D)
            self.saida = nn.Linear(D, 256, bias=False)
            self.saida.weight = self.emb.weight
            if braco == "SCRATCHPAD":
                self.scratch = nn.Parameter(torch.randn(N_SCRATCH, D) * 0.02)
            if braco == "JEPA":
                self.preditor = nn.Sequential(
                    nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
            if braco == "GATED":
                self.gates = nn.ModuleList(
                    nn.Linear(D, 1) for _ in range(CAMADAS))
                for g in self.gates:
                    nn.init.zeros_(g.weight)
                    nn.init.constant_(g.bias, 2.0)

        def forward(self, x):
            T = x.size(1)
            if braco == "SCRATCHPAD":
                s = self.scratch.unsqueeze(0).expand(x.size(0), -1, -1)
                h = torch.cat([s, self.emb(x)], dim=1)
                h = h + self.pos(torch.arange(T + N_SCRATCH))
                total = T + N_SCRATCH
            else:
                h = self.emb(x) + self.pos(torch.arange(T))
                total = T
            mascara = torch.triu(
                torch.full((total, total), float("-inf")), 1)
            if braco == "RECORRENTE":
                for i, bloco in enumerate(self.blocos):
                    h = bloco(h, mascara)
                    if i in REC_MEIO:
                        h = bloco(h, mascara)
            elif braco == "GATED":
                for bloco, gate in zip(self.blocos, self.gates):
                    delta = bloco(h, mascara) - h
                    h = h + torch.sigmoid(gate(h)) * delta
            else:
                for bloco in self.blocos:
                    h = bloco(h, mascara)
            if braco == "SCRATCHPAD":
                h = h[:, N_SCRATCH:, :]
            h = self.ln_f(h)
            return self.saida(h), h

    torch.manual_seed(seed + 700000)
    modelo = Modelo()
    # init emparelhada: copiar do estado BASE o que existe
    with torch.no_grad():
        modelo.emb.weight.copy_(estado["emb.weight"])
        modelo.pos.weight[:CTX].copy_(estado["pos.weight"])
        if braco == "SCRATCHPAD":
            modelo.pos.weight[CTX:].copy_(
                estado["pos.weight"][:N_SCRATCH])
        indices = REC_BLOCOS if braco == "RECORRENTE" else range(CAMADAS)
        for destino, origem in enumerate(indices):
            for nome, p in modelo.blocos[destino].named_parameters():
                p.copy_(estado[f"blocos.{origem}.{nome}"])
            for nome, b in modelo.blocos[destino].named_buffers():
                b.copy_(estado[f"blocos.{origem}.{nome}"])
        modelo.ln_f.weight.copy_(estado["ln_f.weight"])
        modelo.ln_f.bias.copy_(estado["ln_f.bias"])
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_braco(braco), (braco, n, params_braco(braco))
    return modelo


def treinar(braco, seed, val, modulos, estado, batches):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    modelo = construir(braco, estado, seed)
    params_m = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params_m if p.dim() >= 2],
          "weight_decay": 0.1},
         {"params": [p for p in params_m if p.dim() < 2],
          "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    curva, diag = {}, {}
    t0 = time.perf_counter()
    for passo, lote in enumerate(batches, 1):
        xs, ys = [], []
        for m, j in lote:
            dados = modulos["treino"][m]
            xs.append(dados[j:j + CTX])
            ys.append(dados[j + 1:j + CTX + 1])
        x, y = torch.stack(xs), torch.stack(ys)
        logits, h = modelo(x)
        loss = F.cross_entropy(logits.view(-1, 256), y.view(-1))
        if braco == "JEPA":
            pred = F.normalize(modelo.preditor(h[:, :-JEPA_HORIZONTE]), dim=-1)
            alvo = F.normalize(h[:, JEPA_HORIZONTE:].detach(), dim=-1)
            loss_jepa = F.mse_loss(pred, alvo)
            loss = loss + JEPA_LAMBDA * loss_jepa
            diag["jepa_loss"] = round(float(loss_jepa.detach()), 4)
            diag["h_sd"] = round(float(h.detach().std()), 4)
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_m, 1.0)
        opt.step()
        if passo in (200, 400, 600):
            curva[f"loss_val_{passo}"] = round(
                _avaliar(modelo, val), 4)
    dt = time.perf_counter() - t0
    return {"condicao": braco, "seed": seed,
            "elegivel": braco in ELEGIVEIS,
            "params": params_braco(braco),
            "loss_validacao_final": curva["loss_val_600"],
            "curva": curva, "tempo_s": round(dt, 2), "diag": diag}


def _avaliar(modelo, val, lotes=16):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    modelo.eval()
    gerador = torch.Generator().manual_seed(1234)
    perdas = []
    with torch.no_grad():
        for _ in range(lotes):
            x, y = base.lote(val, BATCH, CTX, gerador)
            perdas.append(F.cross_entropy(
                modelo(x)[0].view(-1, 256), y.view(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="pensar-novo-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "4600"))
    assert seed in SEEDS, f"seed {seed} fora de 4600-4611"
    _, val, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    assert man == _manifesto(corpus), "manifesto diverge"
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    assert sum(p.numel() for p in m0.parameters()) == params_base()
    estado = copy.deepcopy(m0.state_dict())
    batches = gerar_batches(seed, modulos["treino"])
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, val, modulos, estado, batches))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "elegivel": braco in ELEGIVEIS,
                        "erro": f"{type(e).__name__}: {e}"})
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("pensar_novo.json").write_text(json.dumps(
        {"experimento": "PENSAR-NOVO-SCREENING", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
