"""Memoria/esparsidade CPU — LEITURA EPISODICA ESPARSA (LEE).

Preparado 2026-12-25, NAO publicado nem lancado. Screening CPU
21,4M antes de qualquer 50M/Kaggle (quota GPU preservada).

Hipotese: a memoria que faltava nao e uma tabela de parametros
(Engram/PLE do EPN: conteudo fixado por hash de ngrama/id de
token, vantagem de arranque que morreu no teste longo Kaggle e
custou 2,5x tempo), nem especialistas com dispatch (MoE top2:
qualidade -0,045 mas tempo 1,056x; LatentMoE nao promoveu), nem
saltar tokens com predictor (MoD: predictor <95% e calibracao
apagou o ganho), nem patching (BLT dominado pelo BPE). E ler,
de forma esparsa e enderecada por conteudo, os estados ocultos
que o proprio modelo ja calculou nesta sequencia: antes dos
blocos 6 e 9, cada posicao consulta (query do estado atual)
chaves/valores projetados do snapshot apos os blocos 2 e 5,
causal, e le so os top-k estados passados mais relevantes
(k=4 ou 8 de 128). Sem tabela nova (conteudo = ativacoes da
sequencia, nao memorizacao de superficie), sem dispatch de
especialistas, sem predictor de salto, sem mudar tokenizacao.
No corpus de codigo, copiar/reusar identificadores e estrutura
passada e exatamente o que uma leitura direta barata facilita;
a atencao densa ja o pode fazer em principio, mas misturada em
12 camadas — o atalho cross-layer esparso testa se acesso
direto e seletivo chega mais depressa a mesma qualidade.

Bracos (5, mesmo job/runner, seeds novas 5300-5311, ordem
rodada, 600 passos, batch 8, ctx 128, AdamW lr 1e-3, corpus
CPython congelado via lab/exp0003.py, amostragem alfa -0,5 com
batches PRE-GERADOS por seed e partilhados entre bracos; init
emparelhada do mesmo estado BASE, FFN fatiado onde estreita):
  BASE        Transformer d384 L12 H6 ff1536 (21.441.792)
  LEE-TOP4    leitura episodica top-4 (elegivel)
  LEE-TOP8    leitura episodica top-8 (elegivel)
  LEE-DENSA   mesma leitura, softmax denso causal (controlo:
              isola esparsidade de "mais uma atencao")
  LEE-PLACEBO top-8 posicoes pseudo-aleatorias causais fixas
              (controlo: mesmos params/compute, zero conteudo)
Params da leitura (2 sitios, projecoes Q/K/V/O dim 128 + LNs +
gate escalar) pagos estreitando o FFN 1536->1493 em todos os
blocos: liquido +1.022 params (+0,0048%, declarado). Init da
leitura identica entre bracos LEE (seed+710000); gate inicial
0,1 (leitura entra pequena, aprende a abrir). Curva de validacao
a cada 100 passos p/ tokens/tempo-ate-qualidade no analisador.
Erro num braco nao apaga os outros. Manifesto preflight sela
corpus/bracos/seeds/params/hash; matriz recalcula e aborta em
mismatch. Gates em analisar_memoria_esparsidade.py; screening
seleciona, nunca promove (licao EPN: vitoria curta = arranque
ate teste longo confirmar).
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

PASSOS, BATCH, CTX = 600, 8, 128
D, CAMADAS, CABECAS = 384, 12, 6
FF_BASE, FF_LEE = 1536, 1493
DIM_LEITURA = 128
SITIOS = {6: 2, 9: 5}          # ler antes do bloco -> snapshot apos
GATE_INICIAL = 0.1
SEEDS = list(range(5300, 5312))
BRACOS = ["BASE", "LEE-TOP4", "LEE-TOP8", "LEE-DENSA", "LEE-PLACEBO"]
ELEGIVEIS = {"LEE-TOP4", "LEE-TOP8"}
TOPK = {"LEE-TOP4": 4, "LEE-TOP8": 8, "LEE-PLACEBO": 8}
ALFA = -0.5
PONTOS_CURVA = [100, 200, 300, 400, 500, 600]


def params_leitura():
    """2 sitios: Q/K/V (384->128) + O (128->384) + 2 LN + gate."""
    qkv = 3 * (D * DIM_LEITURA + DIM_LEITURA)
    saida = DIM_LEITURA * D + D
    por_sitio = qkv + saida + 2 * (2 * D) + 1
    return len(SITIOS) * por_sitio


def params_braco(braco):
    emb = 256 * D + CTX * D
    ff = FF_BASE if braco == "BASE" else FF_LEE
    bloco = (4 * D * D + 4 * D) + (2 * D * ff + ff + D) + 4 * D
    total = emb + CAMADAS * bloco + 2 * D
    if braco != "BASE":
        total += params_leitura()
    return total


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def posicoes_placebo(i, k, total=CTX):
    """k posicoes causais pseudo-aleatorias fixas p/ a query i."""
    rng = random.Random(999000 + i)
    return sorted(rng.sample(range(i + 1), min(k, i + 1)))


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
           "ff_base": FF_BASE, "ff_lee": FF_LEE,
           "dim_leitura": DIM_LEITURA,
           "sitios": {str(k): v for k, v in SITIOS.items()},
           "topk": TOPK, "gate_inicial": GATE_INICIAL,
           "pontos_curva": PONTOS_CURVA}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def preflight():
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    man = _manifesto(corpus)
    Path("memoria-esparsidade-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def construir(braco, estado, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Bloco(nn.Module):
        def __init__(self, ff):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.atn = nn.MultiheadAttention(D, CABECAS,
                                             batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(D, ff), nn.GELU(),
                                     nn.Linear(ff, D))

        def forward(self, x, mascara):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            return x + self.mlp(self.ln2(x))

    class Leitura(nn.Module):
        """Le top-k (ou denso/placebo) do snapshot episodico."""
        def __init__(self):
            super().__init__()
            self.ln_q = nn.LayerNorm(D)
            self.ln_fonte = nn.LayerNorm(D)
            self.q = nn.Linear(D, DIM_LEITURA)
            self.k = nn.Linear(D, DIM_LEITURA)
            self.v = nn.Linear(D, DIM_LEITURA)
            self.o = nn.Linear(DIM_LEITURA, D)
            self.gate = nn.Parameter(torch.tensor(GATE_INICIAL))
            if braco == "LEE-PLACEBO":
                idx = torch.zeros(CTX, TOPK[braco], dtype=torch.long)
                valido = torch.zeros(CTX, TOPK[braco],
                                     dtype=torch.bool)
                for i in range(CTX):
                    pos = posicoes_placebo(i, TOPK[braco])
                    idx[i, :len(pos)] = torch.tensor(pos)
                    valido[i, :len(pos)] = True
                self.register_buffer("idx_placebo", idx)
                self.register_buffer("valido_placebo", valido)

        def forward(self, h, fonte):
            T = h.size(1)
            q = self.q(self.ln_q(h))                 # [B,T,R]
            fonte_n = self.ln_fonte(fonte)
            k = self.k(fonte_n)
            v = self.v(fonte_n)                      # [B,T,R]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(DIM_LEITURA)
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
            if braco == "LEE-DENSA":
                scores = scores.masked_fill(causal, float("-inf"))
                pesos = F.softmax(scores, dim=-1)
                lido = pesos @ v
            elif braco == "LEE-PLACEBO":
                idx = self.idx_placebo[:T]           # [T,k]
                valido = self.valido_placebo[:T]
                sel = scores.gather(
                    2, idx.unsqueeze(0).expand(h.size(0), -1, -1))
                sel = sel.masked_fill(~valido, float("-inf"))
                pesos = F.softmax(sel, dim=-1)       # [B,T,k]
                v_sel = v[:, idx, :]                 # [B,T,k,R]
                lido = (pesos.unsqueeze(-1) * v_sel).sum(2)
            else:
                kk = min(TOPK[braco], T)
                scores = scores.masked_fill(causal, float("-inf"))
                vals, idx = scores.topk(kk, dim=-1)  # causal: -inf
                pesos = F.softmax(vals, dim=-1)      # nunca no top-k
                v_sel = torch.gather(
                    v.unsqueeze(1).expand(-1, T, -1, -1), 2,
                    idx.unsqueeze(-1).expand(-1, -1, -1, DIM_LEITURA))
                lido = (pesos.unsqueeze(-1) * v_sel).sum(2)
            return h + self.gate * self.o(lido)

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(256, D)
            self.pos = nn.Embedding(CTX, D)
            ff = FF_BASE if braco == "BASE" else FF_LEE
            self.blocos = nn.ModuleList(
                Bloco(ff) for _ in range(CAMADAS))
            self.ln_f = nn.LayerNorm(D)
            self.saida = nn.Linear(D, 256, bias=False)
            self.saida.weight = self.emb.weight
            if braco != "BASE":
                # init da leitura identica entre bracos LEE
                torch.manual_seed(seed + 710000)
                self.leituras = nn.ModuleDict(
                    {str(s): Leitura() for s in SITIOS})

        def forward(self, x):
            T = x.size(1)
            h = self.emb(x) + self.pos(torch.arange(T))
            mascara = torch.triu(
                torch.full((T, T), float("-inf")), 1)
            snapshots = {}
            for i, bloco in enumerate(self.blocos):
                if braco != "BASE" and i in SITIOS:
                    h = self.leituras[str(i)](h, snapshots[SITIOS[i]])
                h = bloco(h, mascara)
                if i in SITIOS.values():
                    snapshots[i] = h
            return self.saida(self.ln_f(h))

    torch.manual_seed(seed + 700000)
    modelo = Modelo()
    # init emparelhada: copiar/fatiar do estado BASE
    with torch.no_grad():
        proprio = modelo.state_dict()
        for nome, tensor in estado.items():
            if nome not in proprio:
                continue
            alvo = proprio[nome]
            if tensor.shape == alvo.shape:
                alvo.copy_(tensor)
            elif tensor.dim() == 2:
                alvo.copy_(tensor[:alvo.size(0), :alvo.size(1)])
            elif tensor.dim() == 1:
                alvo.copy_(tensor[:alvo.size(0)])
        modelo.load_state_dict(proprio)
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_braco(braco), (braco, n, params_braco(braco))
    return modelo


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
                modelo(x).view(-1, 256), y.view(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def treinar(braco, seed, val, modulos, estado, batches):
    import torch
    import torch.nn.functional as F
    modelo = construir(braco, estado, seed)
    params_m = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params_m if p.dim() >= 2],
          "weight_decay": 0.1},
         {"params": [p for p in params_m if p.dim() < 2],
          "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    curva = {}
    t0 = time.perf_counter()
    for passo, lote in enumerate(batches, 1):
        xs, ys = [], []
        for m, j in lote:
            dados = modulos["treino"][m]
            xs.append(dados[j:j + CTX])
            ys.append(dados[j + 1:j + CTX + 1])
        x, y = torch.stack(xs), torch.stack(ys)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_m, 1.0)
        opt.step()
        if passo in PONTOS_CURVA:
            curva[str(passo)] = round(_avaliar(modelo, val), 4)
    dt = time.perf_counter() - t0
    diag = {}
    if braco != "BASE":
        diag["gates"] = {s: round(float(modelo.leituras[s].gate), 4)
                         for s in modelo.leituras}
    return {"condicao": braco, "seed": seed,
            "elegivel": braco in ELEGIVEIS,
            "params": params_braco(braco),
            "loss_validacao_final": curva[str(PASSOS)],
            "curva": curva, "tempo_s": round(dt, 2), "diag": diag}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto",
                    default="memoria-esparsidade-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", str(SEEDS[0])))
    assert seed in SEEDS, f"seed {seed} fora de 5300-5311"
    _, val, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    assert man == _manifesto(corpus), "manifesto diverge"
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    assert sum(p.numel() for p in m0.parameters()) == params_braco("BASE")
    estado = copy.deepcopy(m0.state_dict())
    batches = gerar_batches(seed, modulos["treino"])
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, val, modulos, estado,
                               batches))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "elegivel": braco in ELEGIVEIS,
                        "erro": f"{type(e).__name__}: {e}"})
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("memoria_esparsidade.json").write_text(json.dumps(
        {"experimento": "LEITURA-EPISODICA-ESPARSA", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"tempo={r['tempo_s']}"), flush=True)


if __name__ == "__main__":
    main()
