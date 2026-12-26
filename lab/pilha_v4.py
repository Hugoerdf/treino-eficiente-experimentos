"""Pilha-v4 vocabulario grande + vencedores (2026-12-26).

Vocab grande confirmou: ISO32768 tempo0,1192 diff-0,1373;
LARGO24576 tempo0,2922 diff-0,0914 (vs 8192 da geometria).
Bracos: ISO32768 GELU/RELU2; LARGO24576 GELU/RELU2/
RELU2+AUXFREE causal/RELU2+EC causal. Mesmo job/seed,
seeds7100-7111, 9600seq/1200passos, batch8, LR constante
0,004, nGPT+MTP0,3, alvo primario1,70, checkpoints densos.
Ctx iso-bytes130,82/seq e FF/shared/exp iso-params por
formula selada no preflight (bpt medido); falha >3% bytes
ou >0,2% params vs base8192 da geometria. Merges ate32768
so treino. Sonda causal todos bracos. Nada publicado/
treinado; quota Kaggle intacta.
"""
import argparse, bisect, hashlib, heapq, json, math, os, random, re, time
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")
ALFA, LR_PICO = 0.1, 0.004
MTP_LAMBDA = 0.3
ALVO_LOSS_BYTE = 1.70
ALVOS = [1.74, 1.70, 1.65]
BYTES_SEQ_ALVO = 130.82
BATCH = 8
SEQUENCIAS_MAX = 9600
PASSOS_MAX = 1200
CHECKPOINT_PASSOS = [10, 20, 30, 40, 50, 65, 80, 100, 125, 150,
                     175, 200, 250, 300, 350, 400, 450, 500, 550,
                     600, 700, 800, 900, 1000, 1100, 1200]
SEEDS = list(range(7100, 7112))
GEOMETRIAS = {
    "ISO": {"d": 512, "camadas": 16, "cabecas": 8, "ff_base": 1792},
    "LARGO": {"d": 640, "camadas": 10, "cabecas": 10, "ff_base": 2160}}
MODOS = ["BASE", "AUXFREE", "EC_CAUSAL"]
BRACOS = ["ISO_32768", "ISO_32768_RELU2", "LARGO_24576",
          "LARGO_24576_RELU2", "LARGO_24576_RELU2_AUXFREE",
          "LARGO_24576_RELU2_EC"]
ESPEC = {
 "ISO_32768": ("ISO", 32768, "BASE", "GELU"),
 "ISO_32768_RELU2": ("ISO", 32768, "BASE", "RELU2"),
 "LARGO_24576": ("LARGO", 24576, "BASE", "GELU"),
 "LARGO_24576_RELU2": ("LARGO", 24576, "BASE", "RELU2"),
 "LARGO_24576_RELU2_AUXFREE": ("LARGO", 24576, "AUXFREE", "RELU2"),
 "LARGO_24576_RELU2_EC": ("LARGO", 24576, "EC_CAUSAL", "RELU2")}
MOE_E, MOE_K, CAP_MULT = 4, 2, 1.5
BIAS_GAMMA, BIAS_CLAMP = 0.0005, 0.1
# bpt ilustrativo p/ CONFIG inicial/testes; preflight mede e sela.
BPT_ILUSTRATIVO = {"24576": 4.1160, "32768": 4.20}


def params_formula(geometria, vocab, ctx, ff=None, shared=None, exp=None):
    g = GEOMETRIAS[geometria]
    d, camadas, cabecas = g["d"], g["camadas"], g["cabecas"]
    if shared is None:
        ffn = 2 * ff * d + ff
    else:
        ffn = (2 * d * (shared + MOE_E * exp) + d * MOE_E + MOE_E
               + shared + MOE_E * exp)
    bloco = 4 * d * d + ffn + 2 * d + cabecas
    return vocab * d + ctx * d + camadas * bloco + 1 + 2 * d + d * vocab


PARAMS_BASE = {geo: params_formula(geo, 8192, 35, ff=g["ff_base"])
               for geo, g in GEOMETRIAS.items()}


def resolver_config(bpt):
    """Ctx iso-bytes; FF (denso) ou shared/exp (MoE) iso-params.

    MoE: procura shared multiplo16/exp multiplo4 minimizando
    desvio de params; desempate pela razao shared/total perto
    de 640/2160 da pilha-v3. ff registado = largura total."""
    cfg = {}
    for braco, (geo, vocab, modo, ativ) in ESPEC.items():
        g = GEOMETRIAS[geo]
        ctx = max(16, round(BYTES_SEQ_ALVO / bpt[str(vocab)]))
        base = {"d": g["d"], "camadas": g["camadas"],
                "cabecas": g["cabecas"], "ctx": ctx, "vocab": vocab,
                "geometria": geo, "modo": modo, "ativacao": ativ,
                "sequencias": SEQUENCIAS_MAX}
        if modo == "BASE":
            ff = min(range(128, g["ff_base"] + 1, 16),
                     key=lambda f: abs(params_formula(geo, vocab, ctx, ff=f)
                                       - PARAMS_BASE[geo]))
            cfg[braco] = {**base, "ff": ff, "shared": None, "exp": None}
        else:
            melhor = None
            for shared in range(64, 1024, 16):
                for exp in range(32, 512, 4):
                    total = shared + MOE_E * exp
                    if total > g["ff_base"]:
                        continue
                    dev = abs(params_formula(geo, vocab, ctx,
                                             shared=shared, exp=exp)
                              - PARAMS_BASE[geo])
                    chave = (dev, abs(shared / total - 640 / 2160))
                    if melhor is None or chave < melhor[0]:
                        melhor = (chave, shared, exp)
            _, shared, exp = melhor
            cfg[braco] = {**base, "ff": shared + MOE_E * exp,
                          "shared": shared, "exp": exp}
    return {b: cfg[b] for b in BRACOS}


CONFIG = resolver_config(BPT_ILUSTRATIVO)
VOCAB_MAX, CTX_MAX, FF_MAX, D_MAX, CAMADAS_MAX = 32768, 35, 2160, 640, 24


def eh_moe(braco):
    return CONFIG[braco]["modo"] != "BASE"


def params_modelo(braco, config=None):
    c = (config or CONFIG)[braco]
    if eh_moe(braco):
        return params_formula(c["geometria"], c["vocab"], c["ctx"],
                              shared=c["shared"], exp=c["exp"])
    return params_formula(c["geometria"], c["vocab"], c["ctx"], ff=c["ff"])


def params_ativos(braco):
    total = params_modelo(braco)
    if not eh_moe(braco):
        return total
    c = CONFIG[braco]
    return total - c["camadas"] * (MOE_E - MOE_K) * 2 * c["exp"] * c["d"]


def bias_update(bias, carga, gamma=BIAS_GAMMA, clamp=BIAS_CLAMP):
    alvo = 1.0 / len(bias)
    return [max(-clamp, min(clamp, b + (gamma if c < alvo else
            (-gamma if c > alvo else 0.0))))
            for b, c in zip(bias, carga)]


def cap_token_choice(n_tokens):
    return math.ceil(CAP_MULT * MOE_K * n_tokens / MOE_E)


def cap_expert_choice(n_tokens):
    return math.ceil(MOE_K * n_tokens / MOE_E)


def quotas_ec_causal(ctx, camada):
    base = MOE_K * ctx // MOE_E
    resto = MOE_K * ctx - base * MOE_E
    return [base + (1 if (e + camada) % MOE_E < resto else 0)
            for e in range(MOE_E)]


def selecao_ec_causal(probs, camada=0):
    """probs [B][T][E] -> bool [B][T][E], prefixo-estavel.

    Decisao (b,t,e) usa so probs[b,:t+1,e], quota e ritmo.
    Nenhuma outra linha/posicao futura entra."""
    out = []
    for seq in probs:
        T = len(seq)
        quotas = quotas_ec_causal(T, camada)
        escolhidos = [0] * MOE_E
        linhas = []
        for t, linha in enumerate(seq):
            sel = []
            for e in range(MOE_E):
                cap = quotas[e]
                if escolhidos[e] >= cap:
                    aceita = False
                elif cap - escolhidos[e] >= T - t:
                    aceita = True  # forca para cumprir quota
                elif escolhidos[e] >= math.ceil(cap * (t + 1) / T):
                    aceita = False  # a frente do ritmo
                elif t < 4:
                    aceita = linha[e] >= 1.0 / MOE_E
                else:
                    passado = sorted((seq[i][e] for i in range(t)),
                                     reverse=True)
                    idx = min(t - 1, math.ceil(cap / T * t) - 1)
                    aceita = linha[e] >= passado[idx]
                sel.append(bool(aceita))
                escolhidos[e] += bool(aceita)
            linhas.append(sel)
        out.append(linhas)
    return out


def tokens_total(braco):
    return CONFIG[braco]["sequencias"] * CONFIG[braco]["ctx"]


def passos_braco(braco):
    return PASSOS_MAX


def checkpoints_passos(braco):
    return list(CHECKPOINT_PASSOS)


def lr_no_passo(braco, passo):
    """LR constante da receita; passo mantido p/ interface/testes."""
    return LR_PICO


def ordem_bracos(seed):
    i = seed - SEEDS[0]
    base = BRACOS if i < 6 else list(reversed(BRACOS))
    r = i % len(BRACOS)
    return base[r:] + base[:r]


def ate_alvo(curva, ctx, alvo=ALVO_LOSS_BYTE):
    """curva: [(seq, tempo_s, bytes_acum, loss_byte)] ordenada."""
    anterior = None
    for seq, tempo, byt, loss, *_ in curva:
        if loss <= alvo:
            if anterior is None:
                return {"alcancou": True, "censura_esquerda": True,
                        "seq_alvo": float(seq),
                        "tokens_ate_alvo": int(seq * ctx),
                        "tempo_ate_alvo_s": round(tempo, 2),
                        "bytes_ate_alvo": int(byt)}
            s0, t0, b0, l0 = anterior[:4]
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
           "config": config, "seeds": SEEDS, "batch": BATCH,
           "passos": {b: passos_braco(b) for b in BRACOS},
           "checkpoints_passos": {b: checkpoints_passos(b) for b in BRACOS},
           "alfa": ALFA, "lr_pico": LR_PICO,
           "alvo_loss_byte": ALVO_LOSS_BYTE, "alvos": ALVOS,
           "bytes_seq_alvo": BYTES_SEQ_ALVO,
           "params": {b: params_modelo(b, config) for b in BRACOS},
           "params_base_geometria": PARAMS_BASE,
           "tokens_total": {b: config[b]["sequencias"] * config[b]["ctx"]
                            for b in BRACOS},
           "bytes_por_token_amostra": bpt,
           "bytes_por_seq": {b: round(config[b]["ctx"]
                                      * bpt[str(config[b]["vocab"])], 2)
                             for b in BRACOS},
           "mtp_lambda": MTP_LAMBDA, "modos": MODOS,
           "geometrias": GEOMETRIAS,
           "ativacoes": {b: config[b]["ativacao"] for b in BRACOS},
           "params_ativos": {b: params_ativos(b) for b in BRACOS},
           "ec_causal": "quota/ritmo limiar-passado por seq",
           "lr": LR_PICO, "schedule": "constante",
           "merges": [list(p_) for p_ in merges]}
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
    rng = random.Random(seed + 830000)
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
    embedding 24576 e prefixo do 32768, FF menor e prefixo."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = CONFIG[braco]
    d, camadas, cabecas = cfg["d"], cfg["camadas"], cfg["cabecas"]
    ctx, ff, vocab = cfg["ctx"], cfg["ff"], cfg["vocab"]

    def norm(x):
        return F.normalize(x, dim=-1)

    def ativacao(pre):
        if cfg["ativacao"] == "RELU2":
            return F.relu(pre) ** 2
        return F.gelu(pre)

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
            self.indice = indice
            wu = gerar(base + 5, FF_MAX, D_MAX)[:ff, :d]
            wd = gerar(base + 6, D_MAX, FF_MAX)[:d, :ff]
            self.a_a = nn.Parameter(torch.zeros(d))
            self.a_m = nn.Parameter(torch.zeros(d))
            self.log_s_qk = nn.Parameter(
                torch.full((cabecas,), math.log(math.sqrt(DH))))
            self.stat_n = 0
            self.stat_overflow = 0.0
            self.stat_cobertura = 0.0
            self.stat_experts_token = 0.0
            self.carga = [1.0 / MOE_E] * MOE_E
            if eh_moe(braco):
                sh, ex = cfg["shared"], cfg["exp"]
                self.router = nn.Linear(d, MOE_E)
                with torch.no_grad():
                    self.router.weight.copy_(
                        gerar(base + 7, MOE_E, D_MAX)[:, :d])
                    self.router.bias.zero_()
                self.register_buffer("bias", torch.zeros(MOE_E))
                self.wu_s = nn.Parameter(wu[:sh].clone())
                self.wd_s = nn.Parameter(wd[:, :sh].clone())
                self.w1 = nn.Parameter(torch.stack([
                    wu[sh + e * ex:sh + (e + 1) * ex].t().clone()
                    for e in range(MOE_E)]))
                self.w2 = nn.Parameter(torch.stack([
                    wd[:, sh + e * ex:sh + (e + 1) * ex].t().clone()
                    for e in range(MOE_E)]))
                self.log_s_u_s = nn.Parameter(torch.full(
                    (sh,), math.log(math.sqrt(d))))
                self.log_s_u_e = nn.Parameter(torch.full(
                    (MOE_E, ex), math.log(math.sqrt(d))))
            else:
                self.wu = nn.Parameter(wu.clone())
                self.wd = nn.Parameter(wd.clone())
                self.log_s_u = nn.Parameter(torch.full(
                    (ff,), math.log(math.sqrt(d))))

        def matrizes(self):
            ms = [self.wq, self.wk, self.wv, self.wo]
            if eh_moe(braco):
                ms += [self.wu_s, self.wd_s, self.w1, self.w2]
            else:
                ms += [self.wu, self.wd]
            return ms

        def _shared(self, xf):
            u = ativacao((xf @ self.wu_s.t()) * self.log_s_u_s.exp())
            return u @ self.wd_s.t()

        def _experts(self, agrupado):
            u = ativacao(torch.bmm(agrupado, self.w1)
                       * self.log_s_u_e.exp().unsqueeze(1))
            return torch.bmm(u, self.w2)

        def ffn_moe(self, h):
            B, T, dd = h.shape
            N, E, k = B * T, MOE_E, MOE_K
            xf = h.reshape(N, dd)
            probs = F.softmax(self.router(xf), dim=-1)
            modo = cfg["modo"]
            if modo == "EC_CAUSAL":
                with torch.no_grad():
                    sel = torch.tensor(selecao_ec_causal(
                        probs.detach().reshape(B, T, E).tolist(),
                        self.indice), dtype=torch.bool)
                    # agrupamento com padding fixo B*max(quota)
                    quotas = quotas_ec_causal(T, self.indice)
                    cap = B * max(quotas)
                    topi = torch.zeros(E, cap, dtype=torch.long)
                    mascara_sel = torch.zeros(E, cap, dtype=torch.bool)
                    for e in range(E):
                        idx = sel[:, :, e].reshape(-1).nonzero(
                            as_tuple=True)[0]
                        topi[e, :len(idx)] = idx
                        mascara_sel[e, :len(idx)] = True
                    cobertura = float(sel.any(dim=2).float().mean())
                    carga = [float(sel[:, :, e].float().mean()) / k
                             for e in range(E)]
                    experts_token = float(sel.float().sum() / N)
                agrupado = xf[topi] * mascara_sel.unsqueeze(-1)
                y = self._experts(agrupado)
                topv = probs.t().gather(1, topi) * mascara_sel
                with torch.no_grad():
                    denom = xf.new_zeros(N)
                    denom.index_add_(0, topi.reshape(-1),
                                     topv.reshape(-1))
                w_norm = topv / denom[topi].clamp_min(1e-9)
                saida = xf.new_zeros(N, dd)
                saida.index_add_(0, topi.reshape(-1),
                                 (y * w_norm.unsqueeze(-1)).reshape(-1, dd))
                overflow = 0.0
            else:  # AUXFREE token-choice causal
                scores = probs + self.bias
                topi = scores.topk(k, dim=-1).indices
                topv = probs.gather(1, topi)
                pesos = topv / topv.sum(dim=-1, keepdim=True)
                with torch.no_grad():
                    frac = F.one_hot(topi, E).float().sum(dim=1).mean(0) / k
                    carga = [float(v) for v in frac]
                    cobertura = 1.0
                tok = torch.arange(N).repeat_interleave(k)
                esp, w = topi.reshape(-1), pesos.reshape(-1)
                ordem = torch.argsort(esp, stable=True)
                esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
                cont = torch.bincount(esp_s, minlength=E)
                inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                                     cont.cumsum(0)[:-1]])
                pos = torch.arange(N * k) - inicios[esp_s]
                cap = cap_token_choice(N)
                dentro = pos < cap
                agrupado = xf.new_zeros(E, cap, dd)
                agrupado[esp_s[dentro], pos[dentro]] = xf[tok_s[dentro]]
                y = self._experts(agrupado)
                saida = xf.new_zeros(N, dd)
                saida.index_add_(0, tok_s[dentro],
                                 y[esp_s[dentro], pos[dentro]]
                                 * w_s[dentro].unsqueeze(1))
                overflow = float(1 - dentro.float().mean())
                experts_token = float(k) * (1 - overflow)
            if self.training:
                self.stat_n += 1
                self.stat_overflow += overflow
                self.stat_cobertura += cobertura
                self.stat_experts_token += experts_token
                self.carga = carga
            return norm((saida + self._shared(xf)).reshape(B, T, dd))

        @torch.no_grad()
        def atualizar_bias(self):
            if cfg["modo"] != "AUXFREE":
                return
            self.bias.copy_(torch.tensor(
                bias_update([float(v) for v in self.bias], self.carga)))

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
            if eh_moe(braco):
                h_m = self.ffn_moe(h)
            else:
                u = ativacao((h @ self.wu.t()) * self.log_s_u.exp())
                h_m = norm(u @ self.wd.t())
            return norm(h + (0.37 * self.a_m.exp()) * (h_m - h))

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Parameter(
                gerar(710000, VOCAB_MAX, D_MAX)[:vocab, :d].clone())
            self.pos = nn.Parameter(
                gerar(720000, CTX_MAX, D_MAX)[:ctx, :d].clone())
            self.blocos = nn.ModuleList(
                Bloco(i) for i in range(camadas))
            self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
            self.cabeca_mtp = nn.Sequential(
                nn.LayerNorm(d), nn.Linear(d, vocab, bias=False))
            with torch.no_grad():
                self.cabeca_mtp[1].weight.copy_(
                    gerar(740000, VOCAB_MAX, D_MAX)[:vocab, :d])

        def matrizes_ngpt(self):
            ms = [self.emb, self.pos]
            for b in self.blocos:
                ms += b.matrizes()
            return ms

        @torch.no_grad()
        def renormalizar(self):
            for w in self.matrizes_ngpt():
                w.copy_(norm(w))

        def moe_stats(self):
            if not eh_moe(braco):
                return None
            cargas = [b.carga for b in self.blocos]
            media = [sum(c[e] for c in cargas) / camadas
                     for e in range(MOE_E)]
            return {
                "overflow_medio": round(sum(
                    b.stat_overflow / max(1, b.stat_n)
                    for b in self.blocos) / camadas, 4),
                "cobertura_media": round(sum(
                    b.stat_cobertura / max(1, b.stat_n)
                    for b in self.blocos) / camadas, 4),
                "experts_por_token": round(sum(
                    b.stat_experts_token / max(1, b.stat_n)
                    for b in self.blocos) / camadas, 4),
                "carga_final_media": [round(c, 4) for c in media],
                "carga_max_min": round(
                    max(media) / max(1e-9, min(media)), 3),
                "experts_mortos": sum(1 for c in media if c < 0.01)}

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


def sonda_causal(modelo, braco, seed):
    """Perturba futuro (>17) e linha 1; logits linha0 ate17
    nao podem mudar num braco causal. Fora do relogio."""
    import torch
    ctx, vocab = CONFIG[braco]["ctx"], CONFIG[braco]["vocab"]
    assert ctx > 18, ctx
    g = torch.Generator().manual_seed(seed + 990000)
    x = torch.randint(0, vocab, (2, ctx), generator=g)
    x2 = x.clone()
    x2[0, 18:] = torch.randint(0, vocab, (ctx - 18,), generator=g)
    x2[1, :] = torch.randint(0, vocab, (ctx,), generator=g)
    modelo.eval()
    with torch.no_grad():
        a = modelo(x)[0][0, :18]
        b = modelo(x2)[0][0, :18]
    modelo.train()
    dif = float((a - b).abs().max())
    return {"dif_max_prefixo": dif, "tol": 1e-5,
            "passa": dif <= 1e-5,
            "esperado": "passa"}


def treinar(braco, seed, dados, sequencias, offsets_val):
    import torch
    import torch.nn.functional as F
    cfg = CONFIG[braco]
    ctx, vocab = cfg["ctx"], cfg["vocab"]
    passos = passos_braco(braco)
    ckpts = set(checkpoints_passos(braco))
    sequencias = sequencias[:cfg["sequencias"]]
    modelo = construir(braco, seed)
    sonda = sonda_causal(modelo, braco, seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(params, lr=LR_PICO,
                            betas=(0.9, 0.95), weight_decay=0.0)
    curva, tempo_treino, tempo_eval = [], 0.0, 0.0
    bytes_acum = 0
    for passo in range(passos):
        for g in opt.param_groups:
            g["lr"] = lr_no_passo(braco, passo)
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
        for bloco in modelo.blocos:
            bloco.atualizar_bias()
        tempo_treino += time.perf_counter() - t0
        bytes_acum += sum(dados["tam"][int(t)]
                          for t in y1.reshape(-1))
        seq = (passo + 1) * BATCH
        if passo + 1 in ckpts:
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
    return {"condicao": braco, "seed": seed, "vocab": vocab,
            "d": cfg["d"], "camadas": cfg["camadas"],
            "cabecas": cfg["cabecas"], "ctx": ctx,
            "ff": cfg["ff"], "batch": BATCH, "lr_pico": LR_PICO,
            "geometria": cfg["geometria"],
            "modo": cfg["modo"], "ativacao": cfg["ativacao"],
            "sonda_causal": sonda,
            "moe": modelo.moe_stats(),
            "params_ativos": params_ativos(braco), "schedule": "constante",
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
            **ate_alvo(curva, ctx),
            "alvos": {str(a): ate_alvo(curva, ctx, a)
                      for a in ALVOS}}


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    dados_treino = b"".join(bytes(modulos["treino"][m].tolist())
                            for m in sorted(modulos["treino"]))
    merges = treinar_merges(dados_treino, VOCAB_MAX)
    assert len(merges) == VOCAB_MAX - 256, f"merges {len(merges)}"
    amostra = dados_treino[:2_000_000]
    vocabs = sorted({CONFIG[b]["vocab"] for b in BRACOS})
    bpt = {str(v): round(bytes_por_token(merges, v, amostra), 4)
           for v in vocabs}
    assert bpt["32768"] > bpt["24576"], f"bpt nao monotono {bpt}"
    config = resolver_config(bpt)
    bps = {b: config[b]["ctx"] * bpt[str(config[b]["vocab"])]
           for b in BRACOS}
    desvio = max(bps.values()) / min(bps.values()) - 1
    assert desvio <= 0.03, f"iso-bytes desvio {desvio:.3%} {bps}"
    for b in BRACOS:
        base_geo = PARAMS_BASE[config[b]["geometria"]]
        dp = abs(params_modelo(b, config) - base_geo) / base_geo
        assert dp <= 0.002, f"iso-params {b} desvio {dp:.4%}"
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    CONFIG.clear(); CONFIG.update(config)
    for b in BRACOS:
        modelo = construir(b, SEEDS[0])
        n = sum(p.numel() for p in modelo.parameters())
        assert n == params_modelo(b), (b, n, params_modelo(b))
        vocab, ctx = config[b]["vocab"], config[b]["ctx"]
        x = torch.randint(0, vocab, (2, ctx + 2),
                          generator=torch.Generator().manual_seed(7100))
        logits, h = modelo(x[:, :-2])
        loss = F.cross_entropy(logits.reshape(-1, vocab),
                               x[:, 1:-1].reshape(-1))
        # MTP ctx-1 posicoes -> alvo x[:,2:-1] (nao x[:,2:]).
        loss = loss + MTP_LAMBDA * F.cross_entropy(
            modelo.cabeca_mtp(h)[:, :-1].reshape(-1, vocab),
            x[:, 2:-1].reshape(-1))
        assert math.isfinite(loss.item()), f"smoke loss {b}"
        loss.backward()
        normas = [p.grad.norm().item() for p in modelo.parameters()
                  if p.grad is not None]
        assert normas and all(math.isfinite(v) for v in normas), b
        sonda = sonda_causal(modelo, b, SEEDS[0])
        print(f"SONDA {b} dif={sonda['dif_max_prefixo']:.3e} "
              f"passa={sonda['passa']}", flush=True)
        assert sonda["passa"], (b, sonda)
        print(f"SMOKE {b} params={n} ctx={ctx} ff={config[b]['ff']} "
              f"shared={config[b]['shared']} exp={config[b]['exp']} "
              f"loss={loss.item():.4f}", flush=True)
        del modelo
    man = _manifesto(corpus, merges, bpt, config)
    Path("pilha-v4-manifesto.json").write_text(json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} bpt={bpt} "
          f"bytes/seq={man['bytes_por_seq']} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="pilha-v4-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", str(SEEDS[0])))
    assert seed in SEEDS, f"seed {seed} fora de 7100-7111"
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
    for vocab in sorted({CONFIG[b]["vocab"] for b in BRACOS}):
        cod = Codificador(merges, vocab)
        dados = {"tam": tamanhos_tokens(merges, vocab)}
        for split, chave in (("treino", "treino"), ("val", "validacao")):
            dados[split] = {}
            for m, conteudo in modulos[chave].items():
                toks = cod.codificar(bytes(conteudo.tolist()))
                cum, s_ = [], 0
                for t in toks:
                    s_ += dados["tam"][t]
                    cum.append(s_)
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
        Path("pilha-v4.json").write_text(json.dumps(
            {"experimento": "PILHA-V4-VOCAB", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"],
             "tokenizacao_s": tokenizacao_s, "resultados": res},
            indent=1))

    # Aquecimento fora do relogio no braco mais pesado.
    import torch.nn.functional as F
    aquecimento = construir("ISO_32768", seed)
    ctx_a = CONFIG["ISO_32768"]["ctx"]
    x = torch.randint(0, 32768, (2, ctx_a + 2),
                      generator=torch.Generator().manual_seed(seed))
    F.cross_entropy(aquecimento(x[:, :-2])[0].reshape(-1, 32768),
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
