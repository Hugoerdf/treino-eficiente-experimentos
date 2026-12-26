"""Confirmacao vocabulario grande iso-params/iso-bytes (2026-12-26).

Run51843724213 verificada: BPE12288_ISO promoveu (limite tempo
0,2240, diff -0,0533); 16384/24576 sinal forte mas censura
esquerda em 8/10 pares no alvo1,80/checkpoints400seq. Esta
confirmacao usa seeds6900-6911, horizonte2x (9600seq/1200passos),
alvo primario mais duro1,74, checkpoints densos iniciais e
32768. Interacao LARGO D640L10H10 para 8192/12288/16384/24576;
LARGO32768 e inviavel iso-params (embedding+cabeca custam mais
que toda a FF2160) e fica fora declarado, nao escondido.
9 bracos mesmo job/seed, ordem rodada/invertida, init aninhada
por geometria, lista-mestra9600 alfa0,1, batch8, LR0,004
warmup5%+cosine10%, nGPT+MTP lambda0,3. Ctx por bytes/token
medido (iso-bytes130,82/seq), FF multiplo16 que minimiza desvio
de params da geometria; falha fechado >3% bytes ou >0,2% params.
Merges uma vez ate32768 so no treino; vocabs menores prefixos.
Alvos secundarios1,80/1,70 da mesma curva. Avaliacao fora do
relogio. Gates/censura no analisador, sem razoes inventadas.
"""
import argparse, bisect, hashlib, heapq, json, math, os, random, re, time
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")
GEOMETRIAS = {
    "ISO": {"d": 512, "camadas": 16, "cabecas": 8, "ff_base": 1792},
    "LARGO": {"d": 640, "camadas": 10, "cabecas": 10, "ff_base": 2160},
}
ALFA, LR_PICO = 0.1, 0.004
MTP_LAMBDA = 0.3
ALVO_LOSS_BYTE = 1.74
ALVO_SECUNDARIO = 1.80
ALVO_DURO = 1.70
BYTES_SEQ_ALVO = 130.82
SEQUENCIAS, BATCH = 9600, 8
PASSOS = SEQUENCIAS // BATCH
CHECKPOINT_PASSOS = [10, 20, 30, 40, 50, 65, 80, 100, 125, 150,
                     175, 200, 250, 300, 350, 400, 450, 500, 550,
                     600, 700, 800, 900, 1000, 1100, 1200]
CHECKPOINT_SEQ = [p * BATCH for p in CHECKPOINT_PASSOS]
SEEDS = list(range(6900, 6912))
BRACOS = ["ISO_8192", "ISO_12288", "ISO_16384", "ISO_24576",
          "ISO_32768", "LARGO_8192", "LARGO_12288", "LARGO_16384",
          "LARGO_24576"]
VOCABS = {b: int(b.split("_")[1]) for b in BRACOS}
GEOMETRIA_BRACO = {b: b.split("_")[0] for b in BRACOS}
CONFIG_BASE = {
    "ISO_8192": {"vocab": 8192, "ctx": 35, "ff": 1792},
    "LARGO_8192": {"vocab": 8192, "ctx": 35, "ff": 2160},
}
# CONFIG e resolvido no preflight (ctx/ff candidatos por formula
# selada) e recarregado do manifesto em cada job de seed.
CONFIG = dict(CONFIG_BASE)
VOCAB_MAX, CTX_MAX, FF_MAX = 32768, 35, 2160


def params_formula(vocab, ctx, ff, geometria="ISO"):
    g = GEOMETRIAS[geometria]
    d, camadas, cabecas = g["d"], g["camadas"], g["cabecas"]
    emb, pos = vocab * d, ctx * d
    bloco = 4 * d * d + 2 * ff * d + 2 * d + cabecas + ff
    mtp = 2 * d + d * vocab
    return emb + pos + camadas * bloco + 1 + mtp


PARAMS_BASE = {geo: params_formula(8192, 35, g["ff_base"], geo)
               for geo, g in GEOMETRIAS.items()}


def resolver_config(bpt):
    """bpt: {str(vocab): bytes/token}. Formula pre-registada."""
    cfg = {b: dict(c) for b, c in CONFIG_BASE.items()}
    for braco in BRACOS:
        if braco in cfg:
            continue
        geo, vocab = GEOMETRIA_BRACO[braco], VOCABS[braco]
        ctx = max(16, round(BYTES_SEQ_ALVO / bpt[str(vocab)]))
        ff = min(range(128, GEOMETRIAS[geo]["ff_base"] + 1, 16),
                 key=lambda f: abs(params_formula(vocab, ctx, f, geo)
                                   - PARAMS_BASE[geo]))
        cfg[braco] = {"vocab": vocab, "ctx": ctx, "ff": ff}
    return {b: cfg[b] for b in BRACOS}


def params_modelo(braco, config=None):
    c = (config or CONFIG)[braco]
    return params_formula(c["vocab"], c["ctx"], c["ff"],
                          GEOMETRIA_BRACO[braco])


def tokens_total(braco):
    return SEQUENCIAS * CONFIG[braco]["ctx"]


def lr_no_passo(passo):
    """Warmup 5% + cosine ate 10% do pico (passos iguais)."""
    warm = max(1, round(0.05 * PASSOS))
    if passo < warm:
        return LR_PICO * (passo + 1) / warm
    t = (passo - warm) / max(1, PASSOS - warm)
    return LR_PICO * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def ordem_bracos(seed):
    i = SEEDS.index(seed)
    r = i % len(BRACOS)
    ordem = BRACOS[r:] + BRACOS[:r]
    return ordem[::-1] if i >= len(BRACOS) else ordem


def ate_alvo(curva, ctx, alvo=ALVO_LOSS_BYTE):
    """curva: [(seq, tempo_s, bytes_acum, loss_byte)] ordenada."""
    anterior = None
    for seq, tempo, byt, loss in curva:
        if loss <= alvo:
            if anterior is None:
                return {"alcancou": True, "censura_esquerda": True,
                        "seq_alvo": float(seq),
                        "tokens_ate_alvo": int(seq * ctx),
                        "tempo_ate_alvo_s": round(tempo, 2),
                        "bytes_ate_alvo": int(byt)}
            s0, t0, b0, l0 = anterior
            frac = (l0 - alvo) / (l0 - loss) if l0 > loss else 1.0
            seq_alvo = s0 + frac * (seq - s0)
            return {"alcancou": True, "censura_esquerda": False,
                    "seq_alvo": round(seq_alvo, 1),
                    "tokens_ate_alvo": int(round(seq_alvo * ctx)),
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


def bytes_por_token(merges, vocab, amostra):
    cod = Codificador(merges, vocab)
    toks = cod.codificar(amostra)
    return len(amostra) / len(toks)


def _manifesto(corpus, merges, bpt, config=None):
    config = config or CONFIG
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "config": config, "seeds": SEEDS,
           "sequencias": SEQUENCIAS, "batch": BATCH, "passos": PASSOS,
           "checkpoints_seq": CHECKPOINT_SEQ,
           "checkpoints_passos": CHECKPOINT_PASSOS,
           "geometrias": GEOMETRIAS,
           "geometria_braco": GEOMETRIA_BRACO,
           "largo_32768": "inviavel_iso_params_excluido",
           "alfa": ALFA, "lr_pico": LR_PICO,
           "alvo_loss_byte": ALVO_LOSS_BYTE,
           "alvo_secundario": ALVO_SECUNDARIO, "alvo_duro": ALVO_DURO,
           "bytes_seq_alvo": BYTES_SEQ_ALVO,
           "params": {b: params_modelo(b, config) for b in BRACOS},
           "tokens_total": {b: SEQUENCIAS * config[b]["ctx"]
                             for b in BRACOS},
           "bytes_por_token_amostra": bpt,
           "bytes_por_seq": {b: round(config[b]["ctx"]
                                      * bpt[str(config[b]["vocab"])], 2)
                             for b in BRACOS},
           "mtp_lambda": MTP_LAMBDA,
           "schedule": "warmup5pct+cosine10pct",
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


def construir(braco, seed):
    """Init aninhada: cada componente gerado no tamanho maximo com
    gerador proprio e fatiado — backbone identico entre bracos,
    embedding menor e prefixo do maior, FF menor e prefixo."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = CONFIG[braco]
    vocab, ctx, ff = cfg["vocab"], cfg["ctx"], cfg["ff"]
    geo = GEOMETRIAS[GEOMETRIA_BRACO[braco]]
    D, CAMADAS, CABECAS = geo["d"], geo["camadas"], geo["cabecas"]

    def norm(x):
        return F.normalize(x, dim=-1)

    def gerar(offset, *shape):
        g = torch.Generator().manual_seed(seed + offset)
        return torch.empty(*shape).normal_(std=0.02, generator=g)

    DH = D // CABECAS

    class Bloco(nn.Module):
        def __init__(self, indice):
            super().__init__()
            base = 730000 + indice * 100
            self.wq = nn.Parameter(gerar(base + 1, D, D))
            self.wk = nn.Parameter(gerar(base + 2, D, D))
            self.wv = nn.Parameter(gerar(base + 3, D, D))
            self.wo = nn.Parameter(gerar(base + 4, D, D))
            self.wu = nn.Parameter(gerar(base + 5, FF_MAX, D)[:ff].clone())
            self.wd = nn.Parameter(gerar(base + 6, D, FF_MAX)[:, :ff].clone())
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(math.sqrt(DH))))
            self.log_s_u = nn.Parameter(
                torch.full((ff,), math.log(math.sqrt(D))))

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
            self.emb = nn.Parameter(
                gerar(710000, VOCAB_MAX, D)[:vocab].clone())
            self.pos = nn.Parameter(gerar(720000, CTX_MAX, D)[:ctx].clone())
            self.blocos = nn.ModuleList(Bloco(i) for i in range(CAMADAS))
            self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
            self.cabeca_mtp = nn.Sequential(
                nn.LayerNorm(D), nn.Linear(D, vocab, bias=False))
            with torch.no_grad():
                self.cabeca_mtp[1].weight.copy_(
                    gerar(740000, VOCAB_MAX, D)[:vocab])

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

    modelo = Modelo()
    modelo.renormalizar()
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_modelo(braco), (braco, n, params_modelo(braco))
    return modelo


def _janela(toks, cumbytes, byte_offset, ctx):
    """Exatamente ctx+2 tokens. Modulo curto repete ciclicamente
    (deterministico, mesma regra em todos os bracos); vazio vira
    zeros. Sem isto torch.stack rebenta com tamanhos diferentes,
    risco maior em vocab32768/modulos pequenos."""
    n = ctx + 2
    if not toks:
        return [0] * n
    i = bisect.bisect_right(cumbytes, byte_offset) - 1
    i = max(0, min(i, len(toks) - n)) if len(toks) >= n else 0
    janela = toks[i:i + n]
    while len(janela) < n:
        janela = janela + toks[:n - len(janela)]
    return janela


def _montar_lote(lote, dados_split, ctx):
    import torch
    janelas = [_janela(*dados_split[m], j, ctx) for m, j in lote]
    assert all(len(j) == ctx + 2 for j in janelas)
    return torch.stack([torch.tensor(j, dtype=torch.long)
                        for j in janelas])


def _avaliar(modelo, dados, offsets_val, ctx, vocab):
    import torch
    import torch.nn.functional as F
    modelo.eval()
    soma, byt = 0.0, 0
    with torch.no_grad():
        for lote in offsets_val:
            dados_lote = _montar_lote(lote, dados["val"], ctx)
            x, y = dados_lote[:, :ctx], dados_lote[:, 1:ctx + 1]
            logits = modelo(x)[0]
            soma += F.cross_entropy(
                logits.reshape(-1, vocab), y.reshape(-1),
                reduction="sum").item()
            byt += sum(dados["tam"][int(t)] for t in y.reshape(-1))
    modelo.train()
    return soma / byt


def treinar(braco, seed, dados, sequencias, offsets_val):
    import torch
    import torch.nn.functional as F
    cfg = CONFIG[braco]
    vocab, ctx = cfg["vocab"], cfg["ctx"]
    modelo = construir(braco, seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(params, lr=LR_PICO,
                            betas=(0.9, 0.95), weight_decay=0.0)
    curva, tempo_treino, tempo_eval = [], 0.0, 0.0
    bytes_acum = 0
    for passo in range(PASSOS):
        for g in opt.param_groups:
            g["lr"] = lr_no_passo(passo)
        lote = sequencias[passo * BATCH:(passo + 1) * BATCH]
        t0 = time.perf_counter()
        dados_lote = _montar_lote(lote, dados["treino"], ctx)
        x, y1 = dados_lote[:, :ctx], dados_lote[:, 1:ctx + 1]
        logits, h = modelo(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab),
                               y1.reshape(-1))
        lg2 = modelo.cabeca_mtp(h)
        y2 = dados_lote[:, 2:ctx + 2]
        loss = loss + MTP_LAMBDA * F.cross_entropy(
            lg2[:, :-1].reshape(-1, vocab), y2[:, :-1].reshape(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        modelo.renormalizar()
        tempo_treino += time.perf_counter() - t0
        bytes_acum += sum(dados["tam"][int(t)]
                          for t in y1.reshape(-1))
        seq = (passo + 1) * BATCH
        if seq in CHECKPOINT_SEQ:
            te = time.perf_counter()
            loss_byte = _avaliar(modelo, dados, offsets_val, ctx, vocab)
            tempo_eval += time.perf_counter() - te
            curva.append((seq, round(tempo_treino, 2), bytes_acum,
                          round(loss_byte, 4)))
    # guarda de determinismo (ancoras_ok=false no BPE limpo):
    # re-avaliar o mesmo modelo final; divergencia registada.
    te = time.perf_counter()
    loss_repetida = _avaliar(modelo, dados, offsets_val, ctx, vocab)
    tempo_eval += time.perf_counter() - te
    return {"condicao": braco, "seed": seed, "geometria": GEOMETRIA_BRACO[braco], "vocab": vocab, "ctx": ctx,
            "ff": cfg["ff"], "batch": BATCH, "lr_pico": LR_PICO,
            "passos": PASSOS, "params": params_modelo(braco),
            "loss_byte_final": curva[-1][3],
            "loss_repetida": round(loss_repetida, 4),
            "divergencia_reavaliacao": round(
                abs(loss_repetida - curva[-1][3]), 6),
            "curva": [{"seq": s, "tempo_treino_s": t,
                       "bytes_acum": b, "loss_byte": l}
                      for s, t, b, l in curva],
            "tempo_treino_s": round(tempo_treino, 2),
            "tempo_eval_s": round(tempo_eval, 2),
            "bytes_total": bytes_acum, "tokens_total": tokens_total(braco),
            "tokens_s": round(tokens_total(braco) / tempo_treino, 1),
            "bytes_s": round(bytes_acum / tempo_treino, 1),
            "alvo_secundario": ate_alvo(curva, ctx, ALVO_SECUNDARIO),
            "alvo_duro": ate_alvo(curva, ctx, ALVO_DURO),
            **ate_alvo(curva, ctx)}


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    dados_treino = b"".join(bytes(modulos["treino"][m].tolist())
                            for m in sorted(modulos["treino"]))
    merges = treinar_merges(dados_treino, VOCAB_MAX)
    assert len(merges) == VOCAB_MAX - 256, f"merges {len(merges)}"
    amostra = dados_treino[:2_000_000]
    vocabs_unicos = sorted(set(VOCABS.values()))
    bpt = {str(v): round(bytes_por_token(merges, v, amostra), 4)
           for v in vocabs_unicos}
    assert all(bpt[str(b)] > bpt[str(a)] for a, b in
               zip(vocabs_unicos, vocabs_unicos[1:])), \
        f"bpt nao monotono {bpt}"
    config = resolver_config(bpt)
    bps = {b: config[b]["ctx"] * bpt[str(config[b]["vocab"])]
           for b in BRACOS}
    desvio = max(bps.values()) / min(bps.values()) - 1
    assert desvio <= 0.03, f"iso-bytes desvio {desvio:.3%} bps={bps}"
    for b in BRACOS:
        base_geo = PARAMS_BASE[GEOMETRIA_BRACO[b]]
        dp = abs(params_modelo(b, config) - base_geo) / base_geo
        assert dp <= 0.002, f"iso-params {b} desvio {dp:.4%}"
    # Smoke real no runner: instancia os 9 bracos, forward+backward
    # sintetico, params/loss/gradientes finitos. Falha aborta grade.
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    CONFIG.clear(); CONFIG.update(config)
    for b in BRACOS:
        modelo = construir(b, SEEDS[0])
        x = torch.randint(0, config[b]["vocab"],
                          (2, config[b]["ctx"] + 2),
                          generator=torch.Generator().manual_seed(6900))
        logits, h = modelo(x[:, :-2])
        loss = F.cross_entropy(
            logits.reshape(-1, config[b]["vocab"]),
            x[:, 1:-1].reshape(-1))
        # Espelha treinar(): MTP usa ctx-1 posicoes (0..ctx-2)
        # para prever tokens 2..ctx; x tem ctx+2 colunas, logo o
        # alvo e x[:, 2:-1], nao x[:, 2:] (ctx alvos vs ctx-1
        # logits -> batch 70 vs 68 em ctx35).
        loss = loss + MTP_LAMBDA * F.cross_entropy(
            modelo.cabeca_mtp(h)[:, :-1].reshape(
                -1, config[b]["vocab"]), x[:, 2:-1].reshape(-1))
        assert math.isfinite(loss.item()), f"smoke loss {b}"
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all()
                   for p in modelo.parameters()), f"smoke grad {b}"
        print(f"SMOKE {b} params={params_modelo(b)} "
              f"loss={loss.item():.4f}", flush=True)
        del modelo
    man = _manifesto(corpus, merges, bpt, config)
    Path("vocab-grande-confirmacao-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} bpt={bpt} "
          f"bytes/seq={man['bytes_por_seq']} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto",
                    default="vocab-grande-confirmacao-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", str(SEEDS[0])))
    assert seed in SEEDS, f"seed {seed} fora de 6900-6911"
    _, _, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    merges = [tuple(p) for p in man["merges"]]
    bpt = man["bytes_por_token_amostra"]
    assert man["config"] == resolver_config(bpt), "config nao e formula"
    CONFIG.clear(); CONFIG.update(man["config"])
    assert man == _manifesto(corpus, merges, bpt, CONFIG), \
        "manifesto diverge"
    t_tok = time.perf_counter()
    dados_por_vocab = {}
    for vocab in sorted(set(VOCABS.values())):
        cod = Codificador(merges, vocab)
        dados = {"tam": tamanhos_tokens(merges, vocab)}
        for split, chave in (("treino", "treino"), ("val", "validacao")):
            dados[split] = {}
            for m, conteudo in modulos[chave].items():
                toks = cod.codificar(bytes(conteudo.tolist()))
                cum, s = [], 0
                for t in toks:
                    s += dados["tam"][t]
                    cum.append(s)
                dados[split][m] = (toks, cum)
        dados_por_vocab[vocab] = dados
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

    def gravar():
        Path("vocab-grande-confirmacao.json").write_text(json.dumps(
            {"experimento": "VOCAB-GRANDE-CONFIRMACAO", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"],
             "tokenizacao_s": tokenizacao_s, "resultados": res},
            indent=1))

    # Aquecimento fora do relogio: quem corre primeiro nao paga
    # kernels frios na medicao.
    import torch.nn.functional as F
    aquecimento = construir("ISO_8192", seed)
    x = torch.randint(0, 8192, (2, 37),
                      generator=torch.Generator().manual_seed(seed))
    F.cross_entropy(aquecimento(x[:, :-2])[0].reshape(-1, 8192),
                    x[:, 1:-1].reshape(-1)).backward()
    del aquecimento
    for braco in ordem:
        try:
            res.append(treinar(braco, seed,
                               dados_por_vocab[CONFIG[braco]["vocab"]],
                               sequencias, offsets_val))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
        gravar()
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    gravar()
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss_byte={r['loss_byte_final']} "
                 f"tempo={r['tempo_treino_s']} "
                 f"alvo={r['tempo_ate_alvo_s']} "
                 f"div={r['divergencia_reavaliacao']}"), flush=True)


if __name__ == "__main__":
    main()
