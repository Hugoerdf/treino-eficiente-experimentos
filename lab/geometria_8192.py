"""Geometria/contexto sobre BPE8192 ISO (2026-12-25).

Base promovida candidata: BPE8192_ISO D512 L16 H8 FF1792 ctx35,
54.590.081 params; na confirmacao diff loss -0,1179 vs BPE4096,
12/12, alvo 12/12 vs 0/12, tempo total 0,952x. Pergunta: que
geometria, com os MESMOS parametros (+-0,12%) e mesmos bytes
totais de treino, chega a qualidade em menos tempo?

Bracos (vocab8192, nGPT+MTP lambda0,3, batch8 sempre — B4 nao
repete; profundidade nao e 100M depth-only, e troca iso-params):
  BASE_ISO    D512 L16 H8  FF1792 ctx35 seq2400
  PROFUNDO    D448 L24 H7  FF1296 ctx35 seq2400 (estreito+fundo)
  LARGO       D640 L10 H10 FF2160 ctx35 seq2400 (largo+raso)
  FF_LARGO    D512 L12 H8  FF2736 ctx35 seq2400
  FF_ESTREITO D512 L20 H8  FF1232 ctx35 seq2400
  CTX_LONGO   D512 L16 H8  FF1792 ctx70 seq1200 (iso-tokens/bytes,
              metade dos updates — confound declarado do eixo ctx)
  CTX_CURTO   D512 L16 H8  FF1792 ctx18 seq4640 (iso-tokens +-0,6%,
              ~1,93x updates — idem)
DH=64 em todos. LR pico 0,004 igual (schedule por fracao dos
passos de cada braco); geometria otima com LR proprio fica para
confirmacao do vencedor. Init aninhada: componentes gerados no
tamanho maximo (D640/L24/FF2736/ctx70) e fatiados.
Alvo loss_val/byte<=1,82, checkpoints em 12 fracoes iguais dos
passos, avaliacao fora do relogio. Seeds novas 6000-6011, mesmo
job/seed, ordem rodada, lista-mestra de offsets partilhada.
Gates em analisar_geometria_8192.py.
"""
import argparse, bisect, hashlib, heapq, json, math, os, random, re, time
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")
VOCAB = 8192
ALFA, LR_PICO = 0.1, 0.004
MTP_LAMBDA = 0.3
ALVO_LOSS_BYTE = 1.82
BATCH = 8
SEQUENCIAS_MAX = 4640

SEEDS = list(range(6000, 6012))
BRACOS = ["BASE_ISO", "PROFUNDO", "LARGO", "FF_LARGO",
          "FF_ESTREITO", "CTX_LONGO", "CTX_CURTO"]
CONFIG = {
    "BASE_ISO": {"d": 512, "camadas": 16, "cabecas": 8,
                 "ff": 1792, "ctx": 35, "sequencias": 2400},
    "PROFUNDO": {"d": 448, "camadas": 24, "cabecas": 7,
                 "ff": 1296, "ctx": 35, "sequencias": 2400},
    "LARGO": {"d": 640, "camadas": 10, "cabecas": 10,
              "ff": 2160, "ctx": 35, "sequencias": 2400},
    "FF_LARGO": {"d": 512, "camadas": 12, "cabecas": 8,
                 "ff": 2736, "ctx": 35, "sequencias": 2400},
    "FF_ESTREITO": {"d": 512, "camadas": 20, "cabecas": 8,
                    "ff": 1232, "ctx": 35, "sequencias": 2400},
    "CTX_LONGO": {"d": 512, "camadas": 16, "cabecas": 8,
                  "ff": 1792, "ctx": 70, "sequencias": 1200},
    "CTX_CURTO": {"d": 512, "camadas": 16, "cabecas": 8,
                  "ff": 1792, "ctx": 18, "sequencias": 4640}}
VOCAB_MAX, CTX_MAX, FF_MAX, D_MAX, CAMADAS_MAX = 8192, 70, 2736, 640, 24


def params_modelo(braco):
    c = CONFIG[braco]
    d = c["d"]
    emb, pos = VOCAB * d, c["ctx"] * d
    bloco = (4 * d * d + 2 * c["ff"] * d + 2 * d
             + c["cabecas"] + c["ff"])
    mtp = 2 * d + d * VOCAB
    return emb + pos + c["camadas"] * bloco + 1 + mtp


def tokens_total(braco):
    return CONFIG[braco]["sequencias"] * CONFIG[braco]["ctx"]


def passos_braco(braco):
    return CONFIG[braco]["sequencias"] // BATCH


def checkpoints_passos(braco):
    passos = passos_braco(braco)
    return sorted({max(1, round(passos * k / 12))
                   for k in range(1, 13)} | {passos})


def lr_no_passo(passo, passos):
    """Warmup 5% + cosine ate 10% do pico, por fracao do braco."""
    warm = max(1, round(0.05 * passos))
    if passo < warm:
        return LR_PICO * (passo + 1) / warm
    t = (passo - warm) / max(1, passos - warm)
    return LR_PICO * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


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


def _manifesto(corpus, merges, bpt):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "config": CONFIG, "seeds": SEEDS,
           "batch": BATCH, "vocab": VOCAB,
           "passos": {b: passos_braco(b) for b in BRACOS},
           "checkpoints_passos": {b: checkpoints_passos(b)
                                  for b in BRACOS},
           "alfa": ALFA, "lr_pico": LR_PICO,
           "alvo_loss_byte": ALVO_LOSS_BYTE,
           "params": {b: params_modelo(b) for b in BRACOS},
           "tokens_total": {b: tokens_total(b) for b in BRACOS},
           "bytes_por_token_amostra": bpt,
           "bytes_por_seq": {b: round(CONFIG[b]["ctx"]
                                      * bpt[str(VOCAB)], 2)
                             for b in BRACOS},
           "bytes_total_estimado": {
               b: round(CONFIG[b]["sequencias"] * CONFIG[b]["ctx"]
                        * bpt[str(VOCAB)], 1) for b in BRACOS},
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
    rng = random.Random(seed + 820000)
    seqs = []
    for _ in range(SEQUENCIAS_MAX):
        u = rng.random()
        i = next(k for k, c in enumerate(cum) if u <= c)
        j = rng.randrange(max(1, tamanhos[i] - 512))
        seqs.append((nomes[i], j))
    return seqs


def construir(braco, seed):
    """Init aninhada: cada componente gerado no tamanho maximo com
    gerador proprio e fatiado — backbone identico entre bracos,
    embedding do 4096 e prefixo do 8192, FF do ISO e prefixo."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = CONFIG[braco]
    d, camadas, cabecas = cfg["d"], cfg["camadas"], cfg["cabecas"]
    ctx, ff = cfg["ctx"], cfg["ff"]

    def norm(x):
        return F.normalize(x, dim=-1)

    def gerar(offset, *shape):
        g = torch.Generator().manual_seed(seed + offset)
        return torch.empty(*shape).normal_(std=0.02, generator=g)

    DH = d // cabecas

    class Bloco(nn.Module):
        def __init__(self, indice):
            super().__init__()
            base = 730000 + indice * 100
            self.wq = nn.Parameter(
                gerar(base + 1, D_MAX, D_MAX)[:d, :d].clone())
            self.wk = nn.Parameter(
                gerar(base + 2, D_MAX, D_MAX)[:d, :d].clone())
            self.wv = nn.Parameter(
                gerar(base + 3, D_MAX, D_MAX)[:d, :d].clone())
            self.wo = nn.Parameter(
                gerar(base + 4, D_MAX, D_MAX)[:d, :d].clone())
            self.wu = nn.Parameter(
                gerar(base + 5, FF_MAX, D_MAX)[:ff, :d].clone())
            self.wd = nn.Parameter(
                gerar(base + 6, D_MAX, FF_MAX)[:d, :ff].clone())
            self.a_a = nn.Parameter(torch.zeros(d))
            self.a_m = nn.Parameter(torch.zeros(d))
            self.log_s_qk = nn.Parameter(
                torch.full((cabecas,), math.log(math.sqrt(DH))))
            self.log_s_u = nn.Parameter(
                torch.full((ff,), math.log(math.sqrt(d))))

        def matrizes(self):
            return [self.wq, self.wk, self.wv, self.wo, self.wu, self.wd]

        def forward(self, h, mascara):
            B, T, _ = h.shape

            def cab(w):
                return norm((h @ w.t()).view(
                    B, T, cabecas, DH)).transpose(1, 2)
            q, k, v = cab(self.wq), cab(self.wk), cab(self.wv)
            logits = (q @ k.transpose(-2, -1)) * \
                self.log_s_qk.exp().view(1, cabecas, 1, 1)
            pesos = F.softmax(logits + mascara, dim=-1)
            saida = (pesos @ v).transpose(1, 2).reshape(B, T, d)
            h_a = norm(saida @ self.wo.t())
            h = norm(h + (0.25 * self.a_a.exp()) * (h_a - h))
            u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
            h_m = norm(u @ self.wd.t())
            return norm(h + (0.37 * self.a_m.exp()) * (h_m - h))

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Parameter(
                gerar(710000, VOCAB_MAX, D_MAX)[:, :d].clone())
            self.pos = nn.Parameter(
                gerar(720000, CTX_MAX, D_MAX)[:ctx, :d].clone())
            self.blocos = nn.ModuleList(
                Bloco(i) for i in range(camadas))
            self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
            self.cabeca_mtp = nn.Sequential(
                nn.LayerNorm(d), nn.Linear(d, VOCAB, bias=False))
            with torch.no_grad():
                self.cabeca_mtp[1].weight.copy_(
                    gerar(740000, VOCAB_MAX, D_MAX)[:, :d])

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
    """Janela de exatamente ctx+2 tokens, sempre.

    Modulo com menos de ctx+2 tokens (ex.: ficheiro pequeno com
    <72 tokens no CTX_LONGO ctx70) devolvia janela curta e o
    torch.stack do lote rebentava com tensor sizes diferentes —
    os outros bracos (ctx35/18) nao expunham porque 37/20 tokens
    quase todo o modulo tem. Correcao: modulo curto repete
    ciclicamente a partir do inicio (deterministico, mesma regra
    em todos os bracos; modulo >= ctx+2 fica byte-identico ao
    comportamento anterior). Modulo vazio vira zeros.
    """
    n = ctx + 2
    if not toks:
        return [0] * n
    if len(toks) < n:
        return [toks[k % len(toks)] for k in range(n)]
    i = bisect.bisect_right(cumbytes, byte_offset) - 1
    i = max(0, min(i, len(toks) - n))
    return toks[i:i + n]


def _montar_lote(lote, dados_split, ctx):
    import torch
    janelas = [_janela(*dados_split[m], j, ctx) for m, j in lote]
    assert all(len(j) == ctx + 2 for j in janelas), (
        f"janelas heterogeneas ctx={ctx}: "
        f"{[len(j) for j in janelas]}")
    return torch.stack([
        torch.tensor(j, dtype=torch.long) for j in janelas])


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
    ctx = cfg["ctx"]
    passos = passos_braco(braco)
    ckpts = set(checkpoints_passos(braco))
    sequencias = sequencias[:cfg["sequencias"]]
    modelo = construir(braco, seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(params, lr=LR_PICO,
                            betas=(0.9, 0.95), weight_decay=0.0)
    curva, tempo_treino, tempo_eval = [], 0.0, 0.0
    bytes_acum = 0
    for passo in range(passos):
        for g in opt.param_groups:
            g["lr"] = lr_no_passo(passo, passos)
        lote = sequencias[passo * BATCH:(passo + 1) * BATCH]
        t0 = time.perf_counter()
        dados_lote = _montar_lote(lote, dados["treino"], ctx)
        x, y1 = dados_lote[:, :ctx], dados_lote[:, 1:ctx + 1]
        logits, h = modelo(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                               y1.reshape(-1))
        lg2 = modelo.cabeca_mtp(h)
        y2 = dados_lote[:, 2:ctx + 2]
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
        seq = (passo + 1) * BATCH
        if passo + 1 in ckpts:
            te = time.perf_counter()
            loss_byte = _avaliar(modelo, dados, offsets_val, ctx, VOCAB)
            tempo_eval += time.perf_counter() - te
            curva.append((seq, round(tempo_treino, 2), bytes_acum,
                          round(loss_byte, 4)))
    # guarda de determinismo (ancoras_ok=false no BPE limpo):
    # re-avaliar o mesmo modelo final; divergencia registada.
    te = time.perf_counter()
    loss_repetida = _avaliar(modelo, dados, offsets_val, ctx, VOCAB)
    tempo_eval += time.perf_counter() - te
    return {"condicao": braco, "seed": seed, "vocab": VOCAB,
            "d": cfg["d"], "camadas": cfg["camadas"],
            "cabecas": cfg["cabecas"], "ctx": ctx,
            "ff": cfg["ff"], "batch": BATCH, "lr_pico": LR_PICO,
            "passos": passos, "params": params_modelo(braco),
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
            **ate_alvo(curva, ctx)}


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    dados_treino = b"".join(bytes(modulos["treino"][m].tolist())
                            for m in sorted(modulos["treino"]))
    merges = treinar_merges(dados_treino, VOCAB_MAX)
    assert len(merges) == VOCAB_MAX - 256, f"merges {len(merges)}"
    amostra = dados_treino[:2_000_000]
    bpt = {str(VOCAB): round(bytes_por_token(merges, VOCAB, amostra), 4)}
    base = params_modelo("BASE_ISO")
    for b in BRACOS:
        desvio_p = abs(params_modelo(b) / base - 1)
        assert desvio_p <= 0.005, f"iso-params {b} {desvio_p:.3%}"
    bytes_tot = {b: tokens_total(b) * bpt[str(VOCAB)] for b in BRACOS}
    desvio = max(bytes_tot.values()) / min(bytes_tot.values()) - 1
    assert desvio <= 0.01, f"iso-bytes desvio {desvio:.3%} {bytes_tot}"
    man = _manifesto(corpus, merges, bpt)
    Path("geometria-8192-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} bpt={bpt} "
          f"bytes/seq={man['bytes_por_seq']} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto",
                    default="geometria-8192-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", str(SEEDS[0])))
    assert seed in SEEDS, f"seed {seed} fora de 6000-6011"
    _, _, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    merges = [tuple(p) for p in man["merges"]]
    bpt = man["bytes_por_token_amostra"]
    assert man == _manifesto(corpus, merges, bpt), "manifesto diverge"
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

    def gravar():
        Path("geometria-8192.json").write_text(json.dumps(
            {"experimento": "GEOMETRIA-8192-ISO", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"],
             "tokenizacao_s": tokenizacao_s, "resultados": res},
            indent=1))

    for braco in ordem:
        try:
            res.append(treinar(braco, seed, dados,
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
