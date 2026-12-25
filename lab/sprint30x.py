"""Sprint 30x honesto — screening CPU (preparado 2026-12-25, NAO
publicado nem lancado).

Pedido do hugi: "faca como quiser so traga um resultado de 30x
logo". Regra deste desenho: 30x so conta contra BASELINE FORTE,
medido tempo-ate-qualidade no mesmo job/seed/runner. Nada de
multiplicar ganhos sobrepostos de tabelas antigas, nada de alvo
que so um braco alcanca, nada de censura escondida.

Bracos (mesmo job/seed, ordem rodada, init emparelhada):
  BASE_FORTE  BPE4096 iso-bytes ctx38 + nGPT-ELR + MTP D1
              lambda0,3 + alfa0,1, FP32. E a receita promovida
              (nGPT+MTP 50M Kaggle) no instrumento 21,4M/BPE.
              Se o BPE limpo rejeitar 4096, trocar VOCAB_BPE
              pelo vencedor ANTES de lancar e selar no manifesto.
  PILHA       BASE_FORTE + scratchpad 8 latentes (sinal CPU
              -0,0180 7/12) + MoE top2 dentro dos blocos nGPT
              (MoE denso mediu qualidade -0,045 11/12; dentro
              do nGPT e combinacao nova, veredito so do conjunto)
              + BF16 autocast CPU por DISPATCH medido no job
              (so liga se passo <=0,90x FP32 em microbench do
              proprio runner; heterogeneidade BF16 ja provada).
              AP6/alfa dinamico FORA: regime valido era byte/21M
              e morreu sobre EPN50-BPE (+0,0064, 1/8).
  REF_BYTE    byte256 denso classico alfa1,0 FP32. Diagnostico
              historico APENAS: razoes contra ele sao rotuladas
              "referencia fraca" e nunca sao o claim 30x.

Metrica primaria: TEMPO-ATE-QUALIDADE, loss_val/byte <= 1,90
(entre BPE4096 denso medido 1,72@600 n=4 e byte 2,39@600;
alcancavel pelos dois bracos primarios dentro do orcamento).
Checkpoints densos cedo (25..600) para nao fabricar razao com
censura a esquerda. Quem nao alcanca fica censurado: sem claim,
so limite inferior declarado.

Decomposicao obrigatoria do ganho (identidade, nao produto de
tabelas): ganho_tempo = ganho_bytes_necessarios x
ganho_bytes_por_segundo, os dois medidos neste A/B.

Variantes: curta (seeds 5000-5007, 600 passos, resultado
rapido) e confirmacao (seeds 5010-5021, 900 passos). Claim
30x/10x/3x so com mediana pareada >= tier, vitorias >= 7/8
(curta) ou >= 10/12 (confirmacao), os dois bracos alcancando
o alvo nessas seeds e loss final da PILHA nao pior que
BASE+0,005 nats/byte. Ver analisar_sprint30x.py.

Expectativa honesta registada antes de correr: contra baseline
forte, as pecas medidas somam plausivelmente 1,2-3x, nao 30x.
Se der 3x, e 3x. O desenho existe para o numero ser real,
seja ele qual for.
"""
import argparse, bisect, copy, hashlib, heapq, json, math, os, random
import re, time
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")
D, CAMADAS, CABECAS = 384, 12, 6
VOCAB_BPE, CTX_BPE = 4096, 38          # iso-bytes: round(128/3,3665)
VOCAB_BYTE, CTX_BYTE = 256, 128
BATCH = 8
ALFA, LR = 0.1, 1e-3
ALVO_LOSS_BYTE = 1.90
N_SCRATCH = 8
MTP_LAMBDA = 0.3
MOE_E, MOE_SHARED, MOE_EXP, MOE_K = 4, 512, 255, 2
BRACOS = ["BASE_FORTE", "PILHA", "REF_BYTE"]
VARIANTES = {
    "curta": {"seeds": list(range(5000, 5008)), "passos": 600,
              "checkpoints": [25, 50, 75, 100, 150, 200, 300, 400, 500, 600]},
    "confirmacao": {"seeds": list(range(5010, 5022)), "passos": 900,
                    "checkpoints": [25, 50, 75, 100, 150, 200, 300, 400,
                                    500, 600, 700, 800, 900]},
}
TIERS = [30.0, 10.0, 3.0]


def params_braco(braco):
    if braco == "REF_BYTE":
        return 21_441_792
    emb = VOCAB_BPE * D
    pos = (CTX_BPE + (N_SCRATCH if braco == "PILHA" else 0)) * D
    attn = 4 * D * D
    if braco == "PILHA":
        # shared 512 + 4 experts h255 top2 + router + log_s_u:
        # quase iso-total face ao FFN denso (-1536/bloco, declarado).
        ffn = (2 * MOE_SHARED * D + 2 * MOE_E * MOE_EXP * D
               + D * MOE_E + MOE_E + MOE_SHARED + MOE_E * MOE_EXP)
        # So o parametro scratch: as N_SCRATCH posicoes extra ja
        # estao contadas em `pos` acima. Contar 2*N_SCRATCH*D aqui
        # duplicava 3.072 params e fazia o assert da construcao
        # falhar (24.410.185 reais vs 24.413.257 declarados).
        scratch = N_SCRATCH * D
    else:
        ffn = 8 * D * D + 4 * D
        scratch = 0
    bloco = attn + ffn + 2 * D + CABECAS
    mtp = 2 * D + D * VOCAB_BPE
    return emb + pos + CAMADAS * bloco + 1 + mtp + scratch


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def ate_alvo(curva, alvo=ALVO_LOSS_BYTE):
    """curva: [(passo, tempo_s, bytes_acum, loss_byte)] ordenada.
    Interpola tempo/bytes ate loss<=alvo; censurado se nao alcanca.
    Censura a esquerda (1o checkpoint ja abaixo) usa esse
    checkpoint como limite superior, sem inventar tempo menor."""
    anterior = None
    for passo, tempo, byt, loss in curva:
        if loss <= alvo:
            if anterior is None:
                return {"alcancou": True, "censura_esquerda": True,
                        "passo_alvo": float(passo),
                        "tempo_ate_alvo_s": round(tempo, 2),
                        "bytes_ate_alvo": int(byt)}
            p0, t0, b0, l0 = anterior
            frac = (l0 - alvo) / (l0 - loss) if l0 > loss else 1.0
            return {"alcancou": True, "censura_esquerda": False,
                    "passo_alvo": round(p0 + frac * (passo - p0), 1),
                    "tempo_ate_alvo_s": round(t0 + frac * (tempo - t0), 2),
                    "bytes_ate_alvo": int(b0 + frac * (byt - b0))}
        anterior = (passo, tempo, byt, loss)
    return {"alcancou": False, "censura_esquerda": False,
            "passo_alvo": None, "tempo_ate_alvo_s": None,
            "bytes_ate_alvo": None}


def decomposicao(base, pilha):
    """Identidade do ganho, so com os dois alcancando o alvo."""
    if not (base.get("alcancou") and pilha.get("alcancou")):
        return None
    g_tempo = base["tempo_ate_alvo_s"] / pilha["tempo_ate_alvo_s"]
    g_bytes = base["bytes_ate_alvo"] / pilha["bytes_ate_alvo"]
    thr_b = base["bytes_ate_alvo"] / base["tempo_ate_alvo_s"]
    thr_p = pilha["bytes_ate_alvo"] / pilha["tempo_ate_alvo_s"]
    return {"ganho_tempo": round(g_tempo, 4),
            "ganho_bytes_necessarios": round(g_bytes, 4),
            "ganho_bytes_por_segundo": round(thr_p / thr_b, 4)}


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
           "variantes": {k: {"seeds": v["seeds"], "passos": v["passos"],
                             "checkpoints": v["checkpoints"]}
                         for k, v in VARIANTES.items()},
           "vocab_bpe": VOCAB_BPE, "ctx_bpe": CTX_BPE,
           "alfa": ALFA, "lr": LR, "alvo_loss_byte": ALVO_LOSS_BYTE,
           "params": {b: params_braco(b) for b in BRACOS},
           "n_scratch": N_SCRATCH, "mtp_lambda": MTP_LAMBDA,
           "moe": {"E": MOE_E, "shared": MOE_SHARED,
                   "exp": MOE_EXP, "k": MOE_K},
           "dispatch_bf16": "liga se passo<=0.90x FP32 no microbench do job",
           "merges": [list(p) for p in merges]}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def gerar_offsets(seed, modulos, passos, alfa):
    """(modulo, byte_offset) partilhados BASE/PILHA; REF usa alfa=1."""
    nomes = sorted(modulos)
    tamanhos = [len(modulos[m]) for m in nomes]
    w = [t ** alfa for t in tamanhos]
    tot = sum(w)
    cum, s = [], 0.0
    for x in w:
        s += x / tot
        cum.append(s)
    cum[-1] = 1.0
    rng = random.Random(seed + 610000)
    batches = []
    for _ in range(passos):
        lote = []
        for _ in range(BATCH):
            u = rng.random()
            i = next(k for k, c in enumerate(cum) if u <= c)
            j = rng.randrange(max(1, tamanhos[i] - 512))
            lote.append((nomes[i], j))
        batches.append(lote)
    return batches


def construir(braco, estado, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base

    def norm(x):
        return F.normalize(x, dim=-1)

    DH = D // CABECAS
    pilha = braco == "PILHA"

    class BlocoNGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Parameter(torch.empty(D, D))
            self.wk = nn.Parameter(torch.empty(D, D))
            self.wv = nn.Parameter(torch.empty(D, D))
            self.wo = nn.Parameter(torch.empty(D, D))
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(math.sqrt(DH))))
            if pilha:
                self.router = nn.Linear(D, MOE_E)
                self.wu_s = nn.Parameter(torch.empty(MOE_SHARED, D))
                self.wd_s = nn.Parameter(torch.empty(D, MOE_SHARED))
                self.w1 = nn.Parameter(torch.empty(MOE_E, D, MOE_EXP))
                self.w2 = nn.Parameter(torch.empty(MOE_E, MOE_EXP, D))
                self.log_s_u_s = nn.Parameter(
                    torch.full((MOE_SHARED,), math.log(math.sqrt(D))))
                self.log_s_u_e = nn.Parameter(
                    torch.full((MOE_E, MOE_EXP), math.log(math.sqrt(D))))
                self.overflow = 0.0
            else:
                self.wu = nn.Parameter(torch.empty(4 * D, D))
                self.wd = nn.Parameter(torch.empty(D, 4 * D))
                self.log_s_u = nn.Parameter(
                    torch.full((4 * D,), math.log(math.sqrt(D))))

        def matrizes(self):
            ms = [self.wq, self.wk, self.wv, self.wo]
            if pilha:
                ms += [self.wu_s, self.wd_s, self.w1, self.w2]
            else:
                ms += [self.wu, self.wd]
            return ms

        def ffn(self, h):
            if not pilha:
                u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
                return norm(u @ self.wd.t())
            B, T, d = h.shape
            N, E, k = B * T, MOE_E, MOE_K
            xf = h.reshape(N, d)
            probs = F.softmax(self.router(xf), dim=-1)
            topv, topi = probs.topk(k, dim=-1)
            pesos = topv / topv.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                frac = F.one_hot(topi, E).float().sum(dim=1).mean(dim=0) / k
            self.aux = E * (frac.detach() * probs.mean(dim=0)).sum()
            tok = torch.arange(N).repeat_interleave(k)
            esp, w = topi.reshape(-1), pesos.reshape(-1)
            ordem = torch.argsort(esp, stable=True)
            esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
            contagens = torch.bincount(esp_s, minlength=E)
            inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                                 contagens.cumsum(0)[:-1]])
            pos = torch.arange(N * k) - inicios[esp_s]
            cap = math.ceil(1.5 * k * N / E)
            dentro = pos < cap
            agrupado = xf.new_zeros(E, cap, d)
            agrupado[esp_s[dentro], pos[dentro]] = xf[tok_s[dentro]]
            u = F.gelu(torch.bmm(agrupado, self.w1)
                       * self.log_s_u_e.exp().unsqueeze(1))
            y = torch.bmm(u, self.w2)
            saida = xf.new_zeros(N, d)
            saida.index_add_(
                0, tok_s[dentro],
                y[esp_s[dentro], pos[dentro]] * w_s[dentro].unsqueeze(1))
            u_s = F.gelu((xf @ self.wu_s.t()) * self.log_s_u_s.exp())
            saida = saida + u_s @ self.wd_s.t()
            self.overflow = float(1 - dentro.float().mean())
            return norm(saida.reshape(B, T, d))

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
            h_m = self.ffn(h)
            return norm(h + (0.37 * self.a_m.exp()) * (h_m - h))

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.ngpt = braco != "REF_BYTE"
            self.scratch_on = pilha
            if self.ngpt:
                self.emb = nn.Parameter(torch.empty(VOCAB_BPE, D))
                self.pos = nn.Parameter(torch.empty(
                    CTX_BPE + (N_SCRATCH if pilha else 0), D))
                self.blocos = nn.ModuleList(
                    BlocoNGPT() for _ in range(CAMADAS))
                self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
                if pilha:
                    self.scratch = nn.Parameter(
                        torch.randn(N_SCRATCH, D) * 0.02)
                torch.manual_seed(seed + 777)
                self.cabeca_mtp = nn.Sequential(
                    nn.LayerNorm(D), nn.Linear(D, VOCAB_BPE, bias=False))
            else:
                self.corpo = base.Transformer(D, CAMADAS, CABECAS, CTX_BYTE)
                self.corpo.load_state_dict(copy.deepcopy(estado))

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
            if not self.ngpt:
                mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
                h = self.corpo.emb(x) + self.corpo.pos(torch.arange(T))
                for bloco in self.corpo.blocos:
                    h = bloco(h, mascara)
                h = self.corpo.ln_f(h)
                return self.corpo.saida(h), h, 0.0
            if self.scratch_on:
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
            if self.scratch_on:
                h = h[:, N_SCRATCH:, :]
            aux = 0.0
            if pilha:
                aux = sum(b.aux for b in self.blocos) / CAMADAS
            return self.log_s_z.exp() * (h @ self.emb.t()), h, aux

    torch.manual_seed(seed + 700000)
    modelo = Modelo()
    if modelo.ngpt:
        with torch.no_grad():
            nn.init.normal_(modelo.emb, std=0.02)
            modelo.emb[:VOCAB_BYTE].copy_(estado["emb.weight"])
            modelo.pos[:CTX_BPE].copy_(estado["pos.weight"][:CTX_BPE])
            if pilha:
                modelo.pos[CTX_BPE:].copy_(estado["pos.weight"][:N_SCRATCH])
            for i, bloco in enumerate(modelo.blocos):
                p = f"blocos.{i}."
                w_qkv = estado[p + "atn.in_proj_weight"]
                bloco.wq.copy_(w_qkv[:D])
                bloco.wk.copy_(w_qkv[D:2 * D])
                bloco.wv.copy_(w_qkv[2 * D:])
                bloco.wo.copy_(estado[p + "atn.out_proj.weight"])
                w_up = estado[p + "mlp.0.weight"]
                w_dn = estado[p + "mlp.2.weight"]
                if pilha:
                    bloco.wu_s.copy_(w_up[:MOE_SHARED])
                    bloco.wd_s.copy_(w_dn[:, :MOE_SHARED])
                    for e in range(MOE_E):
                        s = MOE_SHARED + e * MOE_EXP
                        bloco.w1[e].copy_(w_up[s:s + MOE_EXP].t())
                        bloco.w2[e].copy_(w_dn[:, s:s + MOE_EXP].t())
                    torch.manual_seed(seed + 555 + i)
                    nn.init.normal_(bloco.router.weight, std=0.02)
                    nn.init.zeros_(bloco.router.bias)
                else:
                    bloco.wu.copy_(w_up)
                    bloco.wd.copy_(w_dn)
        modelo.renormalizar()
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_braco(braco), (braco, n, params_braco(braco))
    return modelo


def _janela_bpe(toks, cumbytes, byte_offset, ctx):
    i = bisect.bisect_right(cumbytes, byte_offset) - 1
    i = max(0, min(i, len(toks) - ctx - 2))
    return toks[i:i + ctx + 2]


def _montar_lote(braco, lote, dados):
    import torch
    xs = []
    if braco == "REF_BYTE":
        for m, j in lote:
            dados_m = dados["byte"]["treino"][m]
            j = max(0, min(j, len(dados_m) - CTX_BYTE - 2))
            xs.append(dados_m[j:j + CTX_BYTE + 2])
        return torch.stack(xs)
    for m, j in lote:
        toks, cum = dados["bpe"]["treino"][m]
        xs.append(torch.tensor(_janela_bpe(toks, cum, j, CTX_BPE),
                               dtype=torch.long))
    return torch.stack(xs)


def _avaliar(modelo, braco, dados, offsets_val):
    import torch
    import torch.nn.functional as F
    modelo.eval()
    ctx = CTX_BYTE if braco == "REF_BYTE" else CTX_BPE
    vocab = VOCAB_BYTE if braco == "REF_BYTE" else VOCAB_BPE
    soma, byt = 0.0, 0
    with torch.no_grad():
        for lote in offsets_val:
            dados_lote = _montar_lote_val(braco, lote, dados)
            x = dados_lote[:, :ctx]
            y = dados_lote[:, 1:ctx + 1]
            logits = modelo(x)[0]
            soma += F.cross_entropy(
                logits.reshape(-1, vocab), y.reshape(-1),
                reduction="sum").item()
            if braco == "REF_BYTE":
                byt += y.numel()
            else:
                tam = dados["tam"]
                byt += sum(tam[int(t)] for t in y.reshape(-1))
    modelo.train()
    return soma / byt


def _montar_lote_val(braco, lote, dados):
    import torch
    xs = []
    if braco == "REF_BYTE":
        for m, j in lote:
            dados_m = dados["byte"]["val"][m]
            j = max(0, min(j, len(dados_m) - CTX_BYTE - 2))
            xs.append(dados_m[j:j + CTX_BYTE + 2])
        return torch.stack(xs)
    for m, j in lote:
        toks, cum = dados["bpe"]["val"][m]
        xs.append(torch.tensor(_janela_bpe(toks, cum, j, CTX_BPE),
                               dtype=torch.long))
    return torch.stack(xs)


def _passo(modelo, braco, dados_lote, opt, params, usar_bf16):
    import torch
    import torch.nn.functional as F
    ctx = CTX_BYTE if braco == "REF_BYTE" else CTX_BPE
    vocab = VOCAB_BYTE if braco == "REF_BYTE" else VOCAB_BPE
    x = dados_lote[:, :ctx]
    y1 = dados_lote[:, 1:ctx + 1]
    contexto = (torch.autocast("cpu", dtype=torch.bfloat16)
                if usar_bf16 else _nulo())
    with contexto:
        logits, h, aux = modelo(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y1.reshape(-1))
        if hasattr(modelo, "cabeca_mtp"):
            lg2 = modelo.cabeca_mtp(h)
            y2 = dados_lote[:, 2:ctx + 2]
            loss = loss + MTP_LAMBDA * F.cross_entropy(
                lg2[:, :-1].reshape(-1, vocab), y2[:, :-1].reshape(-1))
        if not isinstance(aux, float):
            loss = loss + 0.01 * aux
    assert math.isfinite(loss.item()), f"loss nao finita {braco}"
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    if modelo.ngpt:
        modelo.renormalizar()
    return loss.item()


class _nulo:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _dispatch_bf16(modelo, lote_dados):
    """Microbench no proprio runner: BF16 so se passo <=0,90x FP32."""
    import torch
    tempos = {}
    for nome, usar in [("fp32", False), ("bf16", True)]:
        copia = copy.deepcopy(modelo)
        params = list(copia.parameters())
        opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95),
                                weight_decay=0.0)
        try:
            for _ in range(2):
                _passo(copia, "PILHA", lote_dados, opt, params, usar)
            t0 = time.perf_counter()
            for _ in range(6):
                _passo(copia, "PILHA", lote_dados, opt, params, usar)
            tempos[nome] = (time.perf_counter() - t0) / 6
        except Exception as e:
            tempos[nome] = None
            tempos["erro_" + nome] = f"{type(e).__name__}: {e}"
        del copia
    usar = bool(tempos.get("bf16") and tempos.get("fp32")
                and tempos["bf16"] <= 0.90 * tempos["fp32"])
    return usar, {k: (round(v, 4) if isinstance(v, float) else v)
                  for k, v in tempos.items()}


def treinar(braco, seed, variante, dados, estado, batches, offsets_val):
    import torch
    cfg = VARIANTES[variante]
    modelo = construir(braco, estado, seed)
    params = list(modelo.parameters())
    if modelo.ngpt:
        opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95),
                                weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(
            [{"params": [p for p in params if p.dim() >= 2],
              "weight_decay": 0.1},
             {"params": [p for p in params if p.dim() < 2],
              "weight_decay": 0.0}],
            lr=LR, betas=(0.9, 0.95))
    usar_bf16, dispatch = False, None
    if braco == "PILHA":
        lote0 = _montar_lote(braco, batches[0], dados)
        usar_bf16, dispatch = _dispatch_bf16(modelo, lote0)
    ctx = CTX_BYTE if braco == "REF_BYTE" else CTX_BPE
    curva, tempo_treino, tempo_eval = [], 0.0, 0.0
    bytes_acum, tokens_acum = 0, 0
    for passo, lote in enumerate(batches, 1):
        t0 = time.perf_counter()
        dados_lote = _montar_lote(braco, lote, dados)
        _passo(modelo, braco, dados_lote, opt, params, usar_bf16)
        tempo_treino += time.perf_counter() - t0
        y1 = dados_lote[:, 1:ctx + 1]
        tokens_acum += y1.numel()
        if braco == "REF_BYTE":
            bytes_acum += y1.numel()
        else:
            tam = dados["tam"]
            bytes_acum += sum(tam[int(t)] for t in y1.reshape(-1))
        if passo in cfg["checkpoints"]:
            te = time.perf_counter()
            loss_byte = _avaliar(modelo, braco, dados, offsets_val)
            tempo_eval += time.perf_counter() - te
            curva.append((passo, round(tempo_treino, 2), bytes_acum,
                          round(loss_byte, 4)))
    alvo = ate_alvo(curva)
    return {"condicao": braco, "seed": seed, "variante": variante,
            "params": params_braco(braco),
            "loss_byte_final": curva[-1][3],
            "curva": [{"passo": p, "tempo_treino_s": t,
                       "bytes_acum": b, "loss_byte": l}
                      for p, t, b, l in curva],
            "tempo_treino_s": round(tempo_treino, 2),
            "tempo_eval_s": round(tempo_eval, 2),
            "bytes_total": bytes_acum, "tokens_total": tokens_acum,
            "bytes_s": round(bytes_acum / tempo_treino, 1),
            "tokens_s": round(tokens_acum / tempo_treino, 1),
            "bf16_dispatch": {"usar_bf16": usar_bf16, "microbench": dispatch},
            **alvo}


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    dados_treino = b"".join(bytes(modulos["treino"][m].tolist())
                            for m in sorted(modulos["treino"]))
    merges = treinar_merges(dados_treino, VOCAB_BPE)
    assert len(merges) == VOCAB_BPE - 256, \
        f"merges incompletos: {len(merges)}"
    man = _manifesto(corpus, merges)
    Path("sprint30x-manifesto.json").write_text(json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="sprint30x-manifesto.json")
    ap.add_argument("--variante", default="curta",
                    choices=list(VARIANTES))
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    cfg = VARIANTES[args.variante]
    seed = int(os.environ.get("SEED", str(cfg["seeds"][0])))
    assert seed in cfg["seeds"], f"seed {seed} fora de {args.variante}"
    _, val, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    merges = [tuple(p) for p in man["merges"]]
    assert man == _manifesto(corpus, merges), "manifesto diverge"
    t_tok = time.perf_counter()
    cod = Codificador(merges, VOCAB_BPE)
    tam = tamanhos_tokens(merges, VOCAB_BPE)
    dados = {"tam": tam,
             "byte": {"treino": modulos["treino"],
                      "val": modulos["validacao"]},
             "bpe": {}}
    for split, chave in (("treino", "treino"), ("val", "validacao")):
        dados["bpe"][split] = {}
        for m, conteudo in modulos[chave].items():
            toks = cod.codificar(bytes(conteudo.tolist()))
            cum, s = [], 0
            for t in toks:
                s += tam[t]
                cum.append(s)
            dados["bpe"][split][m] = (toks, cum)
    tokenizacao_s = round(time.perf_counter() - t_tok, 2)
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX_BYTE)
    estado = copy.deepcopy(m0.state_dict())
    batches = gerar_offsets(seed, modulos["treino"], cfg["passos"], ALFA)
    batches_ref = gerar_offsets(seed, modulos["treino"], cfg["passos"], 1.0)
    rng_val = random.Random(1234)
    nomes_val = sorted(modulos["validacao"])
    offsets_val = []
    for _ in range(16):
        lote = []
        for _ in range(BATCH):
            m = rng_val.choice(nomes_val)
            lote.append((m, rng_val.randrange(
                max(1, len(modulos["validacao"][m]) - 512))))
        offsets_val.append(lote)
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(
                braco, seed, args.variante, dados, estado,
                batches_ref if braco == "REF_BYTE" else batches,
                offsets_val))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
        Path("sprint30x.json").write_text(json.dumps(
            {"experimento": "SPRINT-30X-HONESTO", "seed": seed,
             "variante": args.variante, "ordem": ordem,
             "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"],
             "tokenizacao_s": tokenizacao_s, "resultados": res}, indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("sprint30x.json").write_text(json.dumps(
        {"experimento": "SPRINT-30X-HONESTO", "seed": seed,
         "variante": args.variante, "ordem": ordem,
         "corpus_hash": corpus["hash_global"],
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
