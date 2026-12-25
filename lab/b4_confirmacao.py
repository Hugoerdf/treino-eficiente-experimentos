"""Confirmacao B4 na receita promovida (preparado 2026-12-25).

Origem: screening execucao-precisao (run 51713696173) fechou B4
finalista forte no denso byte 21,4M: razao mediana tempo-ate-alvo
0,7381, tokens 0,7068, 12/12 vitorias, diff loss final -0,1107.
Pergunta: o ganho transfere para nGPT+MTP ~50M BPE4096?

Modelo: D512 L16 H8 FF2048 (geometria promovida Kaggle), vocab
BPE4096 ctx38 iso-bytes, MTP D1 lambda0,3 (cabeca LN+Linear, como
nos instrumentos CPU sprint50/sprint30x; bloco MTP extra do Kaggle
declarado fora), 54.595.713 params exatos. CPU FP32, 2 threads,
eager — mesmas condicoes de execucao do screening.

Bracos (mesmo job/seed, ordem rodada, init identica, lista-mestra
de 4.800 sequencias partilhada e agrupada por batch; iso-tokens
estrito 182.400 tokens/braco):
  B8       batch8, 600 passos, LR pico 0,004 (promovido)
  B4_SQRT  batch4, 1200 passos, LR pico 0,004/sqrt(2) — PRIMARIO,
           mesma regra sqrt(batch/8) declarada do screening
  B4_LR4   batch4, 1200 passos, LR pico 0,004 — diagnostico:
           separa updates extra de LR menor; nao promove sozinho
Schedule warmup 5% + cosine ate 10% do pico, funcao dos tokens
consumidos (B4 estica em passos, nao em tokens). Alfa 0,1,
AdamW betas (0,9;0,95), wd 0 (nGPT), clip 1,0.

Metrica: tempo/tokens/bytes-ate loss_val/byte <= 1,85, checkpoints
a cada 400 sequencias, avaliacao fora do relogio. Seeds novas
5700-5711. Gates fortes em analisar_b4_confirmacao.py.
"""
import argparse, bisect, hashlib, heapq, json, math, os, random, re, time
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")
D, CAMADAS, CABECAS, FF = 512, 16, 8, 2048
VOCAB, CTX = 4096, 38
ALFA, LR_PICO = 0.1, 0.004
MTP_LAMBDA = 0.3
ALVO_LOSS_BYTE = 1.85
SEQUENCIAS = 4800
CHECKPOINT_SEQ = list(range(400, SEQUENCIAS + 1, 400))
SEEDS = list(range(5700, 5712))
BRACOS = ["B8", "B4_SQRT", "B4_LR4"]
CONFIG = {"B8": {"batch": 8, "lr": LR_PICO},
          "B4_SQRT": {"batch": 4, "lr": LR_PICO / math.sqrt(2)},
          "B4_LR4": {"batch": 4, "lr": LR_PICO}}
TOKENS_TOTAL = SEQUENCIAS * CTX


def params_modelo():
    emb, pos = VOCAB * D, CTX * D
    bloco = 4 * D * D + 2 * FF * D + 2 * D + CABECAS + FF
    mtp = 2 * D + D * VOCAB
    return emb + pos + CAMADAS * bloco + 1 + mtp


def passos_braco(braco):
    return SEQUENCIAS // CONFIG[braco]["batch"]


def lr_no_passo(braco, passo):
    """Warmup 5% + cosine 10%, em fracao de tokens (passos do braco)."""
    total = passos_braco(braco)
    warm = max(1, round(0.05 * total))
    pico = CONFIG[braco]["lr"]
    if passo < warm:
        return pico * (passo + 1) / warm
    t = (passo - warm) / max(1, total - warm)
    return pico * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def ate_alvo(curva, alvo=ALVO_LOSS_BYTE):
    """curva: [(seq, tempo_s, bytes_acum, loss_byte)] ordenada."""
    anterior = None
    for seq, tempo, byt, loss in curva:
        if loss <= alvo:
            if anterior is None:
                return {"alcancou": True, "censura_esquerda": True,
                        "seq_alvo": float(seq),
                        "tokens_ate_alvo": int(seq * CTX),
                        "tempo_ate_alvo_s": round(tempo, 2),
                        "bytes_ate_alvo": int(byt)}
            s0, t0, b0, l0 = anterior
            frac = (l0 - alvo) / (l0 - loss) if l0 > loss else 1.0
            seq_alvo = s0 + frac * (seq - s0)
            return {"alcancou": True, "censura_esquerda": False,
                    "seq_alvo": round(seq_alvo, 1),
                    "tokens_ate_alvo": int(round(seq_alvo * CTX)),
                    "tempo_ate_alvo_s": round(t0 + frac * (tempo - t0), 2),
                    "bytes_ate_alvo": int(b0 + frac * (byt - b0))}
        anterior = (seq, tempo, byt, loss)
    return {"alcancou": False, "censura_esquerda": False,
            "seq_alvo": None, "tokens_ate_alvo": None,
            "tempo_ate_alvo_s": None, "bytes_ate_alvo": None}


# ---------------------------------------------------------- tokenizador
def treinar_merges(dados_treino, vocab_max):
    palavras = {tuple(c): n for c, n in
                Counter(PRETOKEN.findall(dados_treino)).items()}
    pares, onde = Counter(), defaultdict(set)
    for w, n in palavras.items():
        for a, b in zip(w, w[1:]):
            pares[(a, b)] += n
            onde[(a, b)].add(w)
    merges, proximo = [], 256
    heap = [(-n, p) for p, n in pares.items()]
    heapq.heapify(heap)
    while proximo < vocab_max:
        par = None
        while heap:
            negn, p = heapq.heappop(heap)
            if pares.get(p, 0) == -negn and -negn >= 2:
                par = p
                break
        if par is None:
            break
        merges.append(par)
        novo, proximo = proximo, proximo + 1
        for w in list(onde.get(par, ())):
            if w not in palavras:
                continue
            n = palavras.pop(w)
            for a, b in zip(w, w[1:]):
                pares[(a, b)] -= n
                if pares[(a, b)] <= 0:
                    del pares[(a, b)]
                else:
                    heapq.heappush(heap, (-pares[(a, b)], (a, b)))
                onde[(a, b)].discard(w)
            nova, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == par:
                    nova.append(novo)
                    i += 2
                else:
                    nova.append(w[i])
                    i += 1
            nova = tuple(nova)
            palavras[nova] = palavras.get(nova, 0) + n
            for a, b in zip(nova, nova[1:]):
                pares[(a, b)] += n
                onde[(a, b)].add(nova)
                heapq.heappush(heap, (-pares[(a, b)], (a, b)))
    return merges


def tamanhos_tokens(merges, vocab):
    tam = [1] * vocab
    for i, (a, b) in enumerate(merges):
        if 256 + i < vocab:
            tam[256 + i] = tam[a] + tam[b]
    return tam


class Codificador:
    def __init__(self, merges, vocab):
        self.merges = merges[:vocab - 256]
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.cache = {}

    def chunk(self, chunk):
        if chunk in self.cache:
            return self.cache[chunk]
        ids = list(chunk)
        while len(ids) > 1:
            melhor, mr = None, None
            for a, b in zip(ids, ids[1:]):
                r = self.rank.get((a, b))
                if r is not None and (mr is None or r < mr):
                    melhor, mr = (a, b), r
            if melhor is None:
                break
            novo, nova, i = 256 + mr, [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == melhor:
                    nova.append(novo)
                    i += 2
                else:
                    nova.append(ids[i])
                    i += 1
            ids = nova
        self.cache[chunk] = ids
        return ids

    def codificar(self, dados):
        out = []
        for chunk in PRETOKEN.findall(dados):
            out.extend(self.chunk(chunk))
        return out


def _manifesto(corpus, merges):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "config": {b: CONFIG[b] for b in BRACOS}, "seeds": SEEDS,
           "sequencias": SEQUENCIAS, "tokens_total": TOKENS_TOTAL,
           "checkpoints_seq": CHECKPOINT_SEQ, "vocab": VOCAB,
           "ctx": CTX, "d": D, "camadas": CAMADAS, "cabecas": CABECAS,
           "ff": FF, "alfa": ALFA, "lr_pico": LR_PICO,
           "alvo_loss_byte": ALVO_LOSS_BYTE,
           "params": params_modelo(), "mtp_lambda": MTP_LAMBDA,
           "schedule": "warmup5pct+cosine10pct em tokens",
           "merges": [list(p) for p in merges]}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def gerar_sequencias(seed, modulos):
    """Lista-mestra (modulo, byte_offset) alfa0,1, partilhada."""
    nomes = sorted(modulos)
    tamanhos = [len(modulos[m]) for m in nomes]
    w = [t ** ALFA for t in tamanhos]
    tot = sum(w)
    cum, s = [], 0.0
    for x in w:
        s += x / tot
        cum.append(s)
    cum[-1] = 1.0
    rng = random.Random(seed + 620000)
    seqs = []
    for _ in range(SEQUENCIAS):
        u = rng.random()
        i = next(k for k, c in enumerate(cum) if u <= c)
        j = rng.randrange(max(1, tamanhos[i] - 512))
        seqs.append((nomes[i], j))
    return seqs


def construir(seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def norm(x):
        return F.normalize(x, dim=-1)

    DH = D // CABECAS

    class Bloco(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Parameter(torch.empty(D, D))
            self.wk = nn.Parameter(torch.empty(D, D))
            self.wv = nn.Parameter(torch.empty(D, D))
            self.wo = nn.Parameter(torch.empty(D, D))
            self.wu = nn.Parameter(torch.empty(FF, D))
            self.wd = nn.Parameter(torch.empty(D, FF))
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(math.sqrt(DH))))
            self.log_s_u = nn.Parameter(
                torch.full((FF,), math.log(math.sqrt(D))))

        def matrizes(self):
            return [self.wq, self.wk, self.wv, self.wo, self.wu, self.wd]

        def forward(self, h, mascara):
            B, T, _ = h.shape

            def cab(w):
                return norm((h @ w.t()).view(
                    B, T, CABECAS, DH)).transpose(1, 2)
            q, k, v = cab(self.wq), cab(self.wk), cab(self.wv)
            logits = (q @ k.transpose(-2, -1)) * \
                self.log_s_qk.exp().view(1, CABECAS, 1, 1)
            pesos = F.softmax(logits + mascara, dim=-1)
            saida = (pesos @ v).transpose(1, 2).reshape(B, T, D)
            h_a = norm(saida @ self.wo.t())
            h = norm(h + (0.25 * self.a_a.exp()) * (h_a - h))
            u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
            h_m = norm(u @ self.wd.t())
            return norm(h + (0.37 * self.a_m.exp()) * (h_m - h))

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Parameter(torch.empty(VOCAB, D))
            self.pos = nn.Parameter(torch.empty(CTX, D))
            self.blocos = nn.ModuleList(Bloco() for _ in range(CAMADAS))
            self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
            self.cabeca_mtp = nn.Sequential(
                nn.LayerNorm(D), nn.Linear(D, VOCAB, bias=False))

        def matrizes_ngpt(self):
            ms = [self.emb, self.pos]
            for b in self.blocos:
                ms += b.matrizes()
            return ms

        @torch.no_grad()
        def renormalizar(self):
            for w in self.matrizes_ngpt():
                w.copy_(norm(w))

        def forward(self, x):
            T = x.size(1)
            h = norm(self.emb[x] + self.pos[:T])
            mascara = torch.triu(
                torch.full((T, T), float("-inf")), 1)
            for bloco in self.blocos:
                h = bloco(h, mascara)
            return self.log_s_z.exp() * (h @ self.emb.t()), h

    torch.manual_seed(seed + 710000)
    modelo = Modelo()
    with torch.no_grad():
        for p in modelo.matrizes_ngpt():
            nn.init.normal_(p, std=0.02)
    torch.manual_seed(seed + 777)
    nn.init.normal_(modelo.cabeca_mtp[1].weight, std=0.02)
    modelo.renormalizar()
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_modelo(), (n, params_modelo())
    return modelo


def _janela(toks, cumbytes, byte_offset):
    i = bisect.bisect_right(cumbytes, byte_offset) - 1
    i = max(0, min(i, len(toks) - CTX - 2))
    return toks[i:i + CTX + 2]


def _montar_lote(lote, dados_split):
    import torch
    return torch.stack([
        torch.tensor(_janela(*dados_split[m], j), dtype=torch.long)
        for m, j in lote])


def _avaliar(modelo, dados, offsets_val):
    import torch
    import torch.nn.functional as F
    modelo.eval()
    soma, byt = 0.0, 0
    with torch.no_grad():
        for lote in offsets_val:
            dados_lote = _montar_lote(lote, dados["val"])
            x, y = dados_lote[:, :CTX], dados_lote[:, 1:CTX + 1]
            logits = modelo(x)[0]
            soma += F.cross_entropy(
                logits.reshape(-1, VOCAB), y.reshape(-1),
                reduction="sum").item()
            byt += sum(dados["tam"][int(t)] for t in y.reshape(-1))
    modelo.train()
    return soma / byt


def treinar(braco, seed, dados, sequencias, offsets_val):
    import torch
    import torch.nn.functional as F
    batch = CONFIG[braco]["batch"]
    modelo = construir(seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(params, lr=CONFIG[braco]["lr"],
                            betas=(0.9, 0.95), weight_decay=0.0)
    curva, tempo_treino, tempo_eval = [], 0.0, 0.0
    bytes_acum = 0
    for passo in range(passos_braco(braco)):
        for g in opt.param_groups:
            g["lr"] = lr_no_passo(braco, passo)
        lote = sequencias[passo * batch:(passo + 1) * batch]
        t0 = time.perf_counter()
        dados_lote = _montar_lote(lote, dados["treino"])
        x, y1 = dados_lote[:, :CTX], dados_lote[:, 1:CTX + 1]
        logits, h = modelo(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                               y1.reshape(-1))
        lg2 = modelo.cabeca_mtp(h)
        y2 = dados_lote[:, 2:CTX + 2]
        loss = loss + MTP_LAMBDA * F.cross_entropy(
            lg2[:, :-1].reshape(-1, VOCAB), y2[:, :-1].reshape(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        modelo.renormalizar()
        tempo_treino += time.perf_counter() - t0
        bytes_acum += sum(dados["tam"][int(t)]
                          for t in y1.reshape(-1))
        seq = (passo + 1) * batch
        if seq in CHECKPOINT_SEQ:
            te = time.perf_counter()
            loss_byte = _avaliar(modelo, dados, offsets_val)
            tempo_eval += time.perf_counter() - te
            curva.append((seq, round(tempo_treino, 2), bytes_acum,
                          round(loss_byte, 4)))
    return {"condicao": braco, "seed": seed, "batch": batch,
            "lr_pico": CONFIG[braco]["lr"],
            "passos": passos_braco(braco), "params": params_modelo(),
            "loss_byte_final": curva[-1][3],
            "curva": [{"seq": s, "tempo_treino_s": t,
                       "bytes_acum": b, "loss_byte": l}
                      for s, t, b, l in curva],
            "tempo_treino_s": round(tempo_treino, 2),
            "tempo_eval_s": round(tempo_eval, 2),
            "bytes_total": bytes_acum, "tokens_total": TOKENS_TOTAL,
            "tokens_s": round(TOKENS_TOTAL / tempo_treino, 1),
            **ate_alvo(curva)}


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    dados_treino = b"".join(bytes(modulos["treino"][m].tolist())
                            for m in sorted(modulos["treino"]))
    merges = treinar_merges(dados_treino, VOCAB)
    assert len(merges) == VOCAB - 256, f"merges {len(merges)}"
    man = _manifesto(corpus, merges)
    Path("b4-confirmacao-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="b4-confirmacao-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", str(SEEDS[0])))
    assert seed in SEEDS, f"seed {seed} fora de 5700-5711"
    _, _, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    merges = [tuple(p) for p in man["merges"]]
    assert man == _manifesto(corpus, merges), "manifesto diverge"
    t_tok = time.perf_counter()
    cod = Codificador(merges, VOCAB)
    dados = {"tam": tamanhos_tokens(merges, VOCAB)}
    for split, chave in (("treino", "treino"), ("val", "validacao")):
        dados[split] = {}
        for m, conteudo in modulos[chave].items():
            toks = cod.codificar(bytes(conteudo.tolist()))
            cum, s = [], 0
            for t in toks:
                s += dados["tam"][t]
                cum.append(s)
            dados[split][m] = (toks, cum)
    tokenizacao_s = round(time.perf_counter() - t_tok, 2)
    sequencias = gerar_sequencias(seed, modulos["treino"])
    rng_val = random.Random(1234)
    nomes_val = sorted(modulos["validacao"])
    offsets_val = [[(m, rng_val.randrange(
        max(1, len(modulos["validacao"][m]) - 512)))
        for m in [rng_val.choice(nomes_val) for _ in range(8)]]
        for _ in range(16)]
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, dados, sequencias,
                               offsets_val))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
        Path("b4-confirmacao.json").write_text(json.dumps(
            {"experimento": "B4-CONFIRMACAO-50M", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"],
             "tokenizacao_s": tokenizacao_s, "resultados": res},
            indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("b4-confirmacao.json").write_text(json.dumps(
        {"experimento": "B4-CONFIRMACAO-50M", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"],
         "tokenizacao_s": tokenizacao_s, "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss_byte={r['loss_byte_final']} "
                 f"tempo={r['tempo_treino_s']} "
                 f"alvo={r['tempo_ate_alvo_s']}"), flush=True)


if __name__ == "__main__":
    main()
