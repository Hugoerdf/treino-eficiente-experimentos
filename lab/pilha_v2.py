"""Pilha-v2 sobre BPE8192 ISO — decomposicao por peca (2026-12-25).

Preparado, NAO publicado nem treinado. Quota Kaggle intacta.

Origem: BPE8192_ISO fechou candidato forte a baseline
(run 51762530700): diff loss -0,1179 vs BPE4096, 12/12, alvo
1,85 em 12/12 (4096 0/12), tempo total 0,952x. Geometria ISO:
D512 L16 H8, vocab8192, ctx35, FF1792, nGPT+MTP lambda0,3,
54.590.081 params. Sprint30x (scratch+MoE aux+BF16 juntos sobre
BPE4096/21M) deu paridade de tempo (0,987x) sem saber qual peca
ajudou ou matou. Esta pilha-v2 DECOMPOE sobre a nova baseline:

  BASE          BPE8192 ISO exato, FP32 (controlo)
  SCRATCH       BASE + 8 latentes scratchpad (sinal -0,0180 7/12
                no instrumento antigo; custo +8 posicoes sobre
                ctx35 = +23% posicoes, declarado)
  MOE_AUXFREE   FF1792 -> shared512 + 4 experts h320 top2,
                balanceamento por bias na selecao, SEM aux loss
                (T04; MoE denso mediu -0,045 11/12, aux-free
                ataca a competicao aux vs CE). Ativo/token:
                shared+2 experts = largura FF 1152 vs 1792.
  EXPERT_CHOICE mesma geometria MoE, roteamento invertido (T03):
                cada expert escolhe top-cap tokens, overflow 0
                por construcao; cobertura medida (token nao
                escolhido fica so com shared). Sem aux loss.
  BF16          BASE + autocast BF16 CPU por DISPATCH medido no
                job (so liga se passo <=0,90x FP32 em microbench
                do proprio runner; heterogeneidade ja provada).
                Avaliacao sempre FP32.
  COMBO         MOE_AUXFREE + BF16 dispatch. So as pecas
                provaveis e ortogonais (qualidade/token +
                tempo/passo). Scratch fora a priori (custo de
                posicoes, sinal fraco); expert-choice fora
                (mutuamente exclusivo com aux-free, cobertura
                por provar) — se vencer isolado, entra em
                combo-v3, nao se troca o combo depois de ver.

Interacao MEDIDA (nunca produto de tabelas): ganho tempo do
COMBO vs produto dos ganhos MOE_AUXFREE x BF16, por seed;
interacao de loss = diff_combo - (diff_moe + diff_bf16).
Gates em analisar_pilha_v2.py.

Desenho: seeds novas 6100-6111, mesmo job/seed, ordem rodada,
init aninhada identica (componentes gerados no tamanho maximo
e fatiados; FF MoE e particao exata do FF1792 denso: shared =
primeiras 512 linhas, experts = fatias 320 seguintes),
lista-mestra 4.800 sequencias alfa0,1 partilhada, batch8,
600 passos, LR pico 0,004 warmup5%+cosine10%, AdamW
(0,9;0,95) wd0, clip1,0, FP32/2 threads/eager (BF16 so via
dispatch), corpus CPython congelado via lab/exp0003.py,
merges ate 8192 so no treino, manifesto selado fail-closed.

Alvo loss_val/byte <= 1,82 (base ISO: final mediano 1,771,
maximo 1,800 nas 12 seeds da confirmacao — alvo alcancavel
pela base com margem, mais discriminativo que 1,85).
Checkpoints a cada 200 sequencias, avaliacao fora do relogio.
Censura declarada, nunca razao inventada.
"""
import argparse, bisect, copy, hashlib, heapq, json, math, os, random
import re, time
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")
D, CAMADAS, CABECAS = 512, 16, 8
VOCAB, CTX, FF = 8192, 35, 1792
ALFA, LR_PICO = 0.1, 0.004
MTP_LAMBDA = 0.3
ALVO_LOSS_BYTE = 1.82
SEQUENCIAS, BATCH = 4800, 8
PASSOS = SEQUENCIAS // BATCH
CHECKPOINT_SEQ = list(range(200, SEQUENCIAS + 1, 200))
SEEDS = list(range(6100, 6112))
BRACOS = ["BASE", "SCRATCH", "MOE_AUXFREE", "EXPERT_CHOICE",
          "BF16", "COMBO"]
N_SCRATCH = 8
MOE_E, MOE_SHARED, MOE_EXP, MOE_K = 4, 512, 320, 2
CAP_MULT = 1.5
BIAS_GAMMA, BIAS_CLAMP = 0.0005, 0.1
DISPATCH_LIMIAR = 0.90
FF_MAX, CTX_MAX = 2048, CTX + N_SCRATCH


def eh_moe(braco):
    return braco in ("MOE_AUXFREE", "EXPERT_CHOICE", "COMBO")


def params_modelo(braco):
    emb, pos = VOCAB * D, (CTX + (N_SCRATCH if braco == "SCRATCH"
                                   else 0)) * D
    attn = 4 * D * D
    if eh_moe(braco):
        # shared+experts = 512+4*320 = 1792 = FF denso; extra so
        # router (D*E+E) por bloco, declarado (+32.832 total).
        ffn = (2 * D * (MOE_SHARED + MOE_E * MOE_EXP)
               + D * MOE_E + MOE_E + MOE_SHARED + MOE_E * MOE_EXP)
    else:
        ffn = 2 * FF * D + FF
    bloco = attn + ffn + 2 * D + CABECAS
    mtp = 2 * D + D * VOCAB
    scratch = N_SCRATCH * D if braco == "SCRATCH" else 0
    return emb + pos + CAMADAS * bloco + 1 + mtp + scratch


def params_ativos(braco):
    """Params que tocam cada token (MoE: shared + top2 experts)."""
    total = params_modelo(braco)
    if eh_moe(braco):
        inativos = CAMADAS * (MOE_E - MOE_K) * 2 * MOE_EXP * D
        return total - inativos
    return total


def lr_no_passo(passo):
    warm = max(1, round(0.05 * PASSOS))
    if passo < warm:
        return LR_PICO * (passo + 1) / warm
    t = (passo - warm) / max(1, PASSOS - warm)
    return LR_PICO * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def bias_update(bias, carga, gamma=BIAS_GAMMA, clamp=BIAS_CLAMP):
    """Aux-loss-free: sobe bias de expert com carga abaixo de
    1/E, desce o de quem esta acima (passo fixo, clamp)."""
    alvo = 1.0 / len(bias)
    out = []
    for b, c in zip(bias, carga):
        passo = gamma if c < alvo else (-gamma if c > alvo else 0.0)
        out.append(max(-clamp, min(clamp, b + passo)))
    return out


def cap_token_choice(n_tokens):
    return math.ceil(CAP_MULT * MOE_K * n_tokens / MOE_E)


def cap_expert_choice(n_tokens):
    return math.ceil(MOE_K * n_tokens / MOE_E)


def cobertura_tokens(escolhas, n_tokens):
    """escolhas: iteravel de indices de token escolhidos."""
    return len(set(escolhas)) / n_tokens if n_tokens else 0.0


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


def bytes_por_token(merges, vocab, amostra):
    cod = Codificador(merges, vocab)
    toks = cod.codificar(amostra)
    return len(amostra) / len(toks)


def _manifesto(corpus, merges, bpt):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "combo": "MOE_AUXFREE+BF16_DISPATCH",
           "seeds": SEEDS, "sequencias": SEQUENCIAS, "batch": BATCH,
           "passos": PASSOS, "checkpoints_seq": CHECKPOINT_SEQ,
           "d": D, "camadas": CAMADAS, "cabecas": CABECAS,
           "vocab": VOCAB, "ctx": CTX, "ff": FF,
           "alfa": ALFA, "lr_pico": LR_PICO,
           "alvo_loss_byte": ALVO_LOSS_BYTE,
           "n_scratch": N_SCRATCH,
           "moe": {"E": MOE_E, "shared": MOE_SHARED,
                   "exp": MOE_EXP, "k": MOE_K,
                   "cap_mult": CAP_MULT,
                   "bias_gamma": BIAS_GAMMA, "bias_clamp": BIAS_CLAMP},
           "dispatch_limiar": DISPATCH_LIMIAR,
           "params": {b: params_modelo(b) for b in BRACOS},
           "params_ativos": {b: params_ativos(b) for b in BRACOS},
           "bytes_por_token_amostra": bpt,
           "bytes_por_seq": round(CTX * bpt, 2),
           "mtp_lambda": MTP_LAMBDA,
           "schedule": "warmup5pct+cosine10pct",
           "merges": [list(p) for p in merges]}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def gerar_sequencias(seed, modulos):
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
    """Init aninhada identica entre bracos (offsets da confirmacao
    BPE8192): backbone/embedding/posicao iguais; FF MoE e
    particao exata das linhas do FF1792 denso."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    moe = eh_moe(braco)
    expert_choice = braco == "EXPERT_CHOICE"
    scratch_on = braco == "SCRATCH"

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
            wu = gerar(base + 5, FF_MAX, D)[:FF]
            wd = gerar(base + 6, D, FF_MAX)[:, :FF]
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(math.sqrt(DH))))
            self.stat_n = 0
            self.stat_overflow = 0.0
            self.stat_cobertura = 0.0
            self.carga = [1.0 / MOE_E] * MOE_E
            if moe:
                self.router = nn.Linear(D, MOE_E)
                with torch.no_grad():
                    self.router.weight.copy_(gerar(base + 7, MOE_E, D))
                    self.router.bias.zero_()
                self.register_buffer("bias", torch.zeros(MOE_E))
                self.wu_s = nn.Parameter(wu[:MOE_SHARED].clone())
                self.wd_s = nn.Parameter(wd[:, :MOE_SHARED].clone())
                self.w1 = nn.Parameter(torch.stack([
                    wu[MOE_SHARED + e * MOE_EXP:
                       MOE_SHARED + (e + 1) * MOE_EXP].t().clone()
                    for e in range(MOE_E)]))
                self.w2 = nn.Parameter(torch.stack([
                    wd[:, MOE_SHARED + e * MOE_EXP:
                       MOE_SHARED + (e + 1) * MOE_EXP].t().clone()
                    for e in range(MOE_E)]))
                self.log_s_u_s = nn.Parameter(
                    torch.full((MOE_SHARED,), math.log(math.sqrt(D))))
                self.log_s_u_e = nn.Parameter(
                    torch.full((MOE_E, MOE_EXP),
                               math.log(math.sqrt(D))))
            else:
                self.wu = nn.Parameter(wu.clone())
                self.wd = nn.Parameter(wd.clone())
                self.log_s_u = nn.Parameter(
                    torch.full((FF,), math.log(math.sqrt(D))))

        def matrizes(self):
            ms = [self.wq, self.wk, self.wv, self.wo]
            if moe:
                ms += [self.wu_s, self.wd_s, self.w1, self.w2]
            else:
                ms += [self.wu, self.wd]
            return ms

        def _shared(self, xf):
            u = F.gelu((xf @ self.wu_s.t()) * self.log_s_u_s.exp())
            return u @ self.wd_s.t()

        def _experts_agrupados(self, agrupado):
            u = F.gelu(torch.bmm(agrupado, self.w1)
                       * self.log_s_u_e.exp().unsqueeze(1))
            return torch.bmm(u, self.w2)

        def ffn_moe(self, h):
            B, T, d = h.shape
            N, E, k = B * T, MOE_E, MOE_K
            xf = h.reshape(N, d)
            probs = F.softmax(self.router(xf), dim=-1)
            if expert_choice:
                cap = cap_expert_choice(N)
                topv, topi = probs.t().topk(cap, dim=1)  # (E,cap)
                agrupado = xf[topi]                       # (E,cap,d)
                y = self._experts_agrupados(agrupado)
                with torch.no_grad():
                    denom = xf.new_zeros(N)
                    denom.index_add_(0, topi.reshape(-1),
                                     topv.reshape(-1))
                    cobertura = cobertura_tokens(
                        topi.reshape(-1).tolist(), N)
                    carga = [cap / (k * N)] * E
                w_norm = topv / denom[topi].clamp_min(1e-9)
                saida = xf.new_zeros(N, d)
                saida.index_add_(
                    0, topi.reshape(-1),
                    (y * w_norm.unsqueeze(-1)).reshape(-1, d))
                overflow = 0.0
            else:
                # bias so na selecao; pesos das probs sem bias.
                scores = probs + self.bias
                topi = scores.topk(k, dim=-1).indices
                topv = probs.gather(1, topi)
                pesos = topv / topv.sum(dim=-1, keepdim=True)
                with torch.no_grad():
                    frac = F.one_hot(topi, E).float().sum(dim=1) \
                        .mean(dim=0) / k
                    carga = [float(v) for v in frac]
                    cobertura = cobertura_tokens(
                        topi.reshape(-1).tolist(), N)
                tok = torch.arange(N).repeat_interleave(k)
                esp, w = topi.reshape(-1), pesos.reshape(-1)
                ordem = torch.argsort(esp, stable=True)
                esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
                contagens = torch.bincount(esp_s, minlength=E)
                inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                                     contagens.cumsum(0)[:-1]])
                pos = torch.arange(N * k) - inicios[esp_s]
                cap = cap_token_choice(N)
                dentro = pos < cap
                agrupado = xf.new_zeros(E, cap, d)
                agrupado[esp_s[dentro], pos[dentro]] = \
                    xf[tok_s[dentro]]
                y = self._experts_agrupados(agrupado)
                saida = xf.new_zeros(N, d)
                saida.index_add_(
                    0, tok_s[dentro],
                    y[esp_s[dentro], pos[dentro]]
                    * w_s[dentro].unsqueeze(1))
                overflow = float(1 - dentro.float().mean())
            if self.training:
                self.stat_n += 1
                self.stat_overflow += overflow
                self.stat_cobertura += cobertura
                self.carga = carga
            saida = saida + self._shared(xf)
            return norm(saida.reshape(B, T, d))

        @torch.no_grad()
        def atualizar_bias(self):
            if not moe or expert_choice:
                return
            novo = bias_update([float(v) for v in self.bias],
                               self.carga)
            self.bias.copy_(torch.tensor(novo))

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
            if moe:
                h_m = self.ffn_moe(h)
            else:
                u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
                h_m = norm(u @ self.wd.t())
            return norm(h + (0.37 * self.a_m.exp()) * (h_m - h))

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Parameter(gerar(710000, VOCAB, D))
            n_pos = CTX + N_SCRATCH if scratch_on else CTX
            self.pos = nn.Parameter(
                gerar(720000, CTX_MAX, D)[:n_pos].clone())
            self.blocos = nn.ModuleList(Bloco(i) for i in range(CAMADAS))
            self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
            if scratch_on:
                self.scratch = nn.Parameter(
                    gerar(750000, N_SCRATCH, D))
            self.cabeca_mtp = nn.Sequential(
                nn.LayerNorm(D), nn.Linear(D, VOCAB, bias=False))
            with torch.no_grad():
                self.cabeca_mtp[1].weight.copy_(gerar(740000, VOCAB, D))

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
            if scratch_on:
                s = norm(self.scratch).unsqueeze(0).expand(
                    x.size(0), -1, -1)
                h = torch.cat([s, self.emb[x]], dim=1)
                total = T + N_SCRATCH
            else:
                h = self.emb[x]
                total = T
            h = norm(h + self.pos[:total])
            mascara = torch.triu(
                torch.full((total, total), float("-inf")), 1)
            for bloco in self.blocos:
                h = bloco(h, mascara)
            if scratch_on:
                h = h[:, N_SCRATCH:, :]
            return self.log_s_z.exp() * (h @ self.emb.t()), h

    modelo = Modelo()
    modelo.renormalizar()
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_modelo(braco), (braco, n, params_modelo(braco))
    return modelo


def _janela(toks, cumbytes, byte_offset, ctx):
    i = bisect.bisect_right(cumbytes, byte_offset) - 1
    i = max(0, min(i, len(toks) - ctx - 2))
    return toks[i:i + ctx + 2]


def _montar_lote(lote, dados_split):
    import torch
    return torch.stack([
        torch.tensor(_janela(*dados_split[m], j, CTX),
                     dtype=torch.long)
        for m, j in lote])


def _avaliar(modelo, dados, offsets_val):
    """Sempre FP32, fora do relogio de treino."""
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


class _nulo:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _passo(modelo, dados_lote, opt, params, usar_bf16):
    import torch
    import torch.nn.functional as F
    x, y1 = dados_lote[:, :CTX], dados_lote[:, 1:CTX + 1]
    contexto = (torch.autocast("cpu", dtype=torch.bfloat16)
                if usar_bf16 else _nulo())
    with contexto:
        logits, h = modelo(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                               y1.reshape(-1))
        lg2 = modelo.cabeca_mtp(h)
        y2 = dados_lote[:, 2:CTX + 2]
        loss = loss + MTP_LAMBDA * F.cross_entropy(
            lg2[:, :-1].reshape(-1, VOCAB), y2[:, :-1].reshape(-1))
    assert math.isfinite(loss.item()), "loss nao finita"
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    modelo.renormalizar()
    for bloco in modelo.blocos:
        bloco.atualizar_bias()
    return loss.item()


def _dispatch_bf16(modelo, lote_dados):
    """Microbench no proprio runner sobre copia do modelo do
    braco: BF16 so liga se passo <=0,90x FP32."""
    import torch
    tempos = {}
    t0 = time.perf_counter()
    for nome, usar in [("fp32", False), ("bf16", True)]:
        copia = copy.deepcopy(modelo)
        params = list(copia.parameters())
        opt = torch.optim.AdamW(params, lr=LR_PICO,
                                betas=(0.9, 0.95), weight_decay=0.0)
        try:
            for _ in range(2):
                _passo(copia, lote_dados, opt, params, usar)
            ti = time.perf_counter()
            for _ in range(6):
                _passo(copia, lote_dados, opt, params, usar)
            tempos[nome] = (time.perf_counter() - ti) / 6
        except Exception as e:
            tempos[nome] = None
            tempos["erro_" + nome] = f"{type(e).__name__}: {e}"
        del copia
    usar = bool(tempos.get("bf16") and tempos.get("fp32")
                and tempos["bf16"] <= DISPATCH_LIMIAR * tempos["fp32"])
    info = {k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in tempos.items()}
    info["usar_bf16"] = usar
    info["tempo_dispatch_s"] = round(time.perf_counter() - t0, 2)
    return usar, info


def treinar(braco, seed, dados, sequencias, offsets_val):
    import torch
    modelo = construir(braco, seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(params, lr=LR_PICO,
                            betas=(0.9, 0.95), weight_decay=0.0)
    usar_bf16, dispatch = False, None
    if braco in ("BF16", "COMBO"):
        lote0 = _montar_lote(sequencias[:BATCH], dados["treino"])
        usar_bf16, dispatch = _dispatch_bf16(modelo, lote0)
    curva, tempo_treino, tempo_eval = [], 0.0, 0.0
    bytes_acum = 0
    for passo in range(PASSOS):
        for g in opt.param_groups:
            g["lr"] = lr_no_passo(passo)
        lote = sequencias[passo * BATCH:(passo + 1) * BATCH]
        t0 = time.perf_counter()
        dados_lote = _montar_lote(lote, dados["treino"])
        _passo(modelo, dados_lote, opt, params, usar_bf16)
        tempo_treino += time.perf_counter() - t0
        y1 = dados_lote[:, 1:CTX + 1]
        bytes_acum += sum(dados["tam"][int(t)]
                          for t in y1.reshape(-1))
        seq = (passo + 1) * BATCH
        if seq in CHECKPOINT_SEQ:
            te = time.perf_counter()
            loss_byte = _avaliar(modelo, dados, offsets_val)
            tempo_eval += time.perf_counter() - te
            curva.append((seq, round(tempo_treino, 2), bytes_acum,
                          round(loss_byte, 4)))
    te = time.perf_counter()
    loss_repetida = _avaliar(modelo, dados, offsets_val)
    tempo_eval += time.perf_counter() - te
    moe_stats = None
    if eh_moe(braco):
        cargas = [b.carga for b in modelo.blocos]
        carga_media = [sum(c[e] for c in cargas) / CAMADAS
                       for e in range(MOE_E)]
        moe_stats = {
            "overflow_medio": round(
                sum(b.stat_overflow / max(1, b.stat_n)
                    for b in modelo.blocos) / CAMADAS, 4),
            "cobertura_media": round(
                sum(b.stat_cobertura / max(1, b.stat_n)
                    for b in modelo.blocos) / CAMADAS, 4),
            "carga_final_media": [round(c, 4) for c in carga_media],
            "carga_max_min": round(
                max(carga_media) / max(1e-9, min(carga_media)), 3),
            "experts_mortos": sum(1 for c in carga_media if c < 0.01),
            "bias_gama": [round(min(float(b.bias.min()) for b in
                                    modelo.blocos), 4),
                          round(max(float(b.bias.max()) for b in
                                    modelo.blocos), 4)],
        }
    tokens_total = SEQUENCIAS * CTX
    return {"condicao": braco, "seed": seed, "vocab": VOCAB,
            "ctx": CTX, "ff": FF, "batch": BATCH,
            "lr_pico": LR_PICO, "passos": PASSOS,
            "params": params_modelo(braco),
            "params_ativos": params_ativos(braco),
            "usar_bf16": usar_bf16, "dispatch": dispatch,
            "moe": moe_stats,
            "loss_byte_final": curva[-1][3],
            "loss_repetida": round(loss_repetida, 4),
            "divergencia_reavaliacao": round(
                abs(loss_repetida - curva[-1][3]), 6),
            "curva": [{"seq": s, "tempo_treino_s": t,
                       "bytes_acum": b, "loss_byte": l}
                      for s, t, b, l in curva],
            "tempo_treino_s": round(tempo_treino, 2),
            "tempo_eval_s": round(tempo_eval, 2),
            "bytes_total": bytes_acum, "tokens_total": tokens_total,
            "tokens_s": round(tokens_total / tempo_treino, 1),
            "bytes_s": round(bytes_acum / tempo_treino, 1),
            **ate_alvo(curva)}


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    dados_treino = b"".join(bytes(modulos["treino"][m].tolist())
                            for m in sorted(modulos["treino"]))
    merges = treinar_merges(dados_treino, VOCAB)
    assert len(merges) == VOCAB - 256, f"merges {len(merges)}"
    bpt = round(bytes_por_token(merges, VOCAB,
                                dados_treino[:2_000_000]), 4)
    bps = CTX * bpt
    assert abs(bps / 128 - 1) <= 0.05, f"bytes/seq {bps}"
    man = _manifesto(corpus, merges, bpt)
    Path("pilha-v2-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} bpt={bpt} "
          f"bytes/seq={man['bytes_por_seq']} "
          f"params={man['params']} ativos={man['params_ativos']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="pilha-v2-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", str(SEEDS[0])))
    assert seed in SEEDS, f"seed {seed} fora de 6100-6111"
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
        Path("pilha-v2.json").write_text(json.dumps(
            {"experimento": "PILHA-V2-8192", "seed": seed,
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
                 f"bf16={r['usar_bf16']} "
                 f"div={r['divergencia_reavaliacao']}"), flush=True)


if __name__ == "__main__":
    main()
