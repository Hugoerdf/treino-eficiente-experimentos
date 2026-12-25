"""Pesquisa lote 1 — Expert Threshold + Hyperball (preparado
2026-12-25, NAO publicado nem lancado).

Reimplementacao propria a partir das ideias publicadas (sem copiar
codigo de terceiros):
- Expert Threshold (ET) routing: cada especialista mantem um
  limiar EMA do quantil-alvo dos seus logits de router; token
  ativa especialista se logit > limiar (decisao causal, sem olhar
  outros tokens do batch), taxa de ativacao alvo k/E por
  especialista, sem aux loss de balanceamento. Adaptacao declarada
  ao nosso orcamento curto: warmup 50 passos em token-choice top2
  enquanto a EMA calibra (o paper usa milhares de passos de
  expert-choice; aqui 600 passos no total).
- Hyperball: wrapper de otimizador que fixa a norma de Frobenius
  de cada matriz de pesos no raio inicial R e normaliza a direcao
  do update do Adam: W <- R*Normalize(W - eta*R*Normalize(u)),
  u = passo que o Adam daria. Aplicado so as matrizes dos blocos
  (atencao+MLP); embeddings/LN/bias ficam AdamW normal. Dois eta
  pre-registados (0,02 e 0,05; 0,05 aproxima o passo relativo
  tipico do Adam lr1e-3 neste instrumento).

Desenho pareado, instrumento 21,4M CPU (d384 L12 H6 ctx128
byte256, corpus CPython congelado via lab/exp0003.py), seeds
novas 5500-5511, 600 passos, batch 8, alfa 0,1, batches
pre-gerados partilhados, init emparelhada, ordem rodada,
avaliacao fora do relogio. Nao duplica lanes a correr (BPE limpo
4700s, SCALE-PROBE 4800s, sprint50 4900s, sprint30x 5000s).

Bracos (pai = controlo pareado):
  DENSO          pai do Hyperball (21.441.792)
  HYPERBALL_002  eta=0,02
  HYPERBALL_005  eta=0,05
  MOE_TOP2       pai do ET: token-choice top2 + aux Switch 0,01,
                 iso-total (mesma construcao do sprint50)
  MOE_ET         threshold routing, sem aux, alvo medio 2
                 especialistas/token, capacidade 1,5x do esperado

Gates (analisar_pesquisa_lote1.py): avanca se diff loss final
medio vs pai <= -0,010 E >=8/12 vitorias E tempo <=1,10x pai.
ET extra: especialistas/token medio em [1,6;2,4], overflow <5%,
sem especialista morto (utilizacao media >=5% do alvo).
Hyperball: no maximo 1 eta avanca (o de menor diff).
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

PASSOS, BATCH, CTX = 600, 8, 128
D, CAMADAS, CABECAS, VOCAB = 384, 12, 6, 256
SEEDS = list(range(5500, 5512))
BRACOS = ["DENSO", "HYPERBALL_002", "HYPERBALL_005",
          "MOE_TOP2", "MOE_ET"]
PAI = {"HYPERBALL_002": "DENSO", "HYPERBALL_005": "DENSO",
       "MOE_ET": "MOE_TOP2"}
ALFA, LR = 0.1, 1e-3
MOE_E, MOE_SHARED, MOE_EXP, MOE_K = 4, 512, 255, 2
ET_WARMUP, ET_BETA = 50, 0.95
ET_TAXA = MOE_K / MOE_E          # ativacao alvo por especialista
HYPERBALL_ETA = {"HYPERBALL_002": 0.02, "HYPERBALL_005": 0.05}
PARAMS = 21_441_792


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def gerar_batches(seed, modulos_treino):
    nomes = sorted(modulos_treino)
    tamanhos = [len(modulos_treino[m]) for m in nomes]
    w = [t ** ALFA for t in tamanhos]
    tot = sum(w)
    cum, s = [], 0.0
    for x in w:
        s += x / tot
        cum.append(s)
    cum[-1] = 1.0
    rng = random.Random(seed + 610000)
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


def limiar_quantil(valores_ordenados_desc, taxa):
    """Quantil (1-taxa): valor tal que ~taxa fracao fica acima.
    valores ordenados descendente; funcao pura testavel sem torch."""
    n = len(valores_ordenados_desc)
    k = min(n - 1, max(0, int(round(taxa * n)) - 1))
    return valores_ordenados_desc[k]


def ema_limiar(anterior, novo, beta=ET_BETA, primeiro=False):
    return novo if primeiro else beta * anterior + (1 - beta) * novo


def passo_hyperball_norma(eta):
    """Comprimento relativo do passo antes da projecao: eta (por
    construcao); funcao pura para testes/documentacao."""
    return eta


def _manifesto(corpus):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "pai": PAI, "seeds": SEEDS, "alfa": ALFA, "lr": LR,
           "passos": PASSOS, "params": PARAMS,
           "moe": {"E": MOE_E, "shared": MOE_SHARED,
                   "exp": MOE_EXP, "k": MOE_K},
           "et": {"warmup": ET_WARMUP, "beta": ET_BETA,
                  "taxa": ET_TAXA},
           "hyperball_eta": HYPERBALL_ETA}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def construir(braco, estado, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base

    class MoEFFN(nn.Module):
        def __init__(self, et):
            super().__init__()
            self.et = et
            self.router = nn.Linear(D, MOE_E)
            self.shared1 = nn.Linear(D, MOE_SHARED)
            self.shared2 = nn.Linear(MOE_SHARED, D)
            self.w1 = nn.Parameter(torch.empty(MOE_E, D, MOE_EXP))
            self.b1 = nn.Parameter(torch.zeros(MOE_E, MOE_EXP))
            self.w2 = nn.Parameter(torch.empty(MOE_E, MOE_EXP, D))
            self.b2 = nn.Parameter(torch.zeros(MOE_E, D))
            nn.init.normal_(self.w1, std=0.02)
            nn.init.normal_(self.w2, std=0.02)
            self.register_buffer("limiar", torch.zeros(MOE_E))
            self.register_buffer("limiar_init",
                                 torch.zeros(1, dtype=torch.bool))
            self.passo = 0
            self.stats = {"overflow": 0.0, "esp_por_token": 0.0,
                          "util": [0.0] * MOE_E, "n": 0}

        def _agrupar(self, xf, tok, esp, w):
            N, E = xf.size(0), MOE_E
            ordem = torch.argsort(esp, stable=True)
            esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
            contagens = torch.bincount(esp_s, minlength=E)
            inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                                 contagens.cumsum(0)[:-1]])
            pos = torch.arange(esp_s.numel()) - inicios[esp_s]
            cap = math.ceil(1.5 * MOE_K * N / E)
            dentro = pos < cap
            agrupado = xf.new_zeros(E, cap, D)
            agrupado[esp_s[dentro], pos[dentro]] = xf[tok_s[dentro]]
            h = F.gelu(torch.bmm(agrupado, self.w1)
                       + self.b1.unsqueeze(1))
            y = torch.bmm(h, self.w2) + self.b2.unsqueeze(1)
            saida = xf.new_zeros(N, D)
            saida.index_add_(
                0, tok_s[dentro],
                y[esp_s[dentro], pos[dentro]] * w_s[dentro].unsqueeze(1))
            with torch.no_grad():
                if not self.training:
                    return saida
                self.stats["overflow"] += float(1 - dentro.float().mean()) \
                    if dentro.numel() else 0.0
                util = contagens.float() / max(N, 1)
                for e in range(E):
                    self.stats["util"][e] += float(util[e])
                self.stats["n"] += 1
            return saida

        def forward(self, x):
            B, T, d = x.shape
            N, E, k = B * T, MOE_E, MOE_K
            xf = x.reshape(N, d)
            logits = self.router(xf)
            probs = F.softmax(logits, dim=-1)
            if self.training:
                self.passo += 1
            usa_et = self.et and self.passo > ET_WARMUP
            if usa_et:
                sel = logits > self.limiar.unsqueeze(0)   # (N,E) causal
                pesos_sel = probs * sel
                soma = pesos_sel.sum(dim=-1, keepdim=True)
                pesos_norm = torch.where(
                    soma > 0, pesos_sel / soma.clamp_min(1e-9),
                    pesos_sel)
                tok, esp = sel.nonzero(as_tuple=True)
                w = pesos_norm[tok, esp]
                with torch.no_grad():
                    if self.training:
                        self.stats["esp_por_token"] += float(
                            sel.float().sum(1).mean())
                aux = xf.new_zeros(())
            else:
                topv, topi = probs.topk(k, dim=-1)
                pesos = topv / topv.sum(dim=-1, keepdim=True)
                tok = torch.arange(N).repeat_interleave(k)
                esp, w = topi.reshape(-1), pesos.reshape(-1)
                if self.et:
                    aux = xf.new_zeros(())
                else:
                    with torch.no_grad():
                        frac = F.one_hot(topi, E).float().sum(1).mean(0) / k
                    aux = 0.01 * E * (frac.detach()
                                      * probs.mean(0)).sum()
            saida = self._agrupar(xf, tok, esp, w)
            saida = saida + self.shared2(F.gelu(self.shared1(xf)))
            if self.et and self.training:
                with torch.no_grad():
                    ordenado = logits.detach().sort(
                        dim=0, descending=True).values
                    idx = min(N - 1, max(0, int(round(ET_TAXA * N)) - 1))
                    novo = ordenado[idx]
                    if not bool(self.limiar_init):
                        self.limiar.copy_(novo)
                        self.limiar_init.fill_(True)
                    else:
                        self.limiar.mul_(ET_BETA).add_(
                            novo, alpha=1 - ET_BETA)
            return saida.reshape(B, T, d), aux

    class BlocoMoE(nn.Module):
        def __init__(self, bloco_denso, et):
            super().__init__()
            self.ln1, self.ln2 = bloco_denso.ln1, bloco_denso.ln2
            self.atn = bloco_denso.atn
            self.ffn = MoEFFN(et)

        def forward(self, x, mascara):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            y, aux = self.ffn(self.ln2(x))
            return x + y, aux

    corpo = base.Transformer(D, CAMADAS, CABECAS, CTX)
    corpo.load_state_dict(copy.deepcopy(estado))
    if braco in ("MOE_TOP2", "MOE_ET"):
        torch.manual_seed(seed + 555)
        blocos = nn.ModuleList()
        for bloco in corpo.blocos:
            bm = BlocoMoE(bloco, et=(braco == "MOE_ET"))
            w_up = bloco.mlp[0].weight.detach()
            b_up = bloco.mlp[0].bias.detach()
            w_dn = bloco.mlp[2].weight.detach()
            b_dn = bloco.mlp[2].bias.detach()
            with torch.no_grad():
                bm.ffn.shared1.weight.copy_(w_up[:MOE_SHARED])
                bm.ffn.shared1.bias.copy_(b_up[:MOE_SHARED])
                bm.ffn.shared2.weight.copy_(w_dn[:, :MOE_SHARED])
                bm.ffn.shared2.bias.copy_(b_dn)
                for e in range(MOE_E):
                    s = MOE_SHARED + e * MOE_EXP
                    bm.ffn.w1[e].copy_(w_up[s:s + MOE_EXP].t())
                    bm.ffn.b1[e].copy_(b_up[s:s + MOE_EXP])
                    bm.ffn.w2[e].copy_(w_dn[:, s:s + MOE_EXP].t())
                    bm.ffn.b2[e].zero_()
                nn.init.normal_(bm.ffn.router.weight, std=0.02)
                nn.init.zeros_(bm.ffn.router.bias)
            blocos.append(bm)
        corpo.blocos = blocos
    n = sum(p.numel() for p in corpo.parameters())
    assert n == PARAMS, (braco, n, PARAMS)
    return corpo


def _forward(corpo, braco, x):
    import torch
    T = x.size(1)
    mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
    h = corpo.emb(x) + corpo.pos(torch.arange(T))
    aux = 0.0
    for bloco in corpo.blocos:
        if braco in ("MOE_TOP2", "MOE_ET"):
            h, a = bloco(h, mascara)
            aux = aux + a
        else:
            h = bloco(h, mascara)
    h = corpo.ln_f(h)
    return corpo.saida(h), (aux / CAMADAS if braco in
                            ("MOE_TOP2", "MOE_ET") else 0.0)


def _avaliar(corpo, braco, val):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    corpo.eval()
    gerador = torch.Generator().manual_seed(1234)
    perdas = []
    with torch.no_grad():
        for _ in range(16):
            x, y = base.lote(val, BATCH, CTX, gerador)
            perdas.append(F.cross_entropy(
                _forward(corpo, braco, x)[0].reshape(-1, VOCAB),
                y.reshape(-1)).item())
    corpo.train()
    return sum(perdas) / len(perdas)


def _matrizes_hyperball(corpo):
    """Matrizes dos blocos (atencao in/out + MLP up/down)."""
    mats = []
    for bloco in corpo.blocos:
        mats += [bloco.atn.in_proj_weight, bloco.atn.out_proj.weight,
                 bloco.mlp[0].weight, bloco.mlp[2].weight]
    return mats


def treinar(braco, seed, val, modulos, estado, batches):
    import torch
    import torch.nn.functional as F
    corpo = construir(braco, estado, seed)
    params = list(corpo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2],
          "weight_decay": 0.0 if braco in HYPERBALL_ETA else 0.1},
         {"params": [p for p in params if p.dim() < 2],
          "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    eta = HYPERBALL_ETA.get(braco)
    mats = _matrizes_hyperball(corpo) if eta else []
    raios = [float(p.detach().norm()) for p in mats]
    tempo_treino, tempo_eval = 0.0, 0.0
    loss_val = None
    for passo, lote in enumerate(batches, 1):
        t0 = time.perf_counter()
        dados = torch.stack([modulos["treino"][m][j:j + CTX + 1]
                             for m, j in lote])
        x, y = dados[:, :CTX], dados[:, 1:CTX + 1]
        logits, aux = _forward(corpo, braco, x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                               y.reshape(-1))
        if not isinstance(aux, float):
            loss = loss + aux
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        antes = [p.detach().clone() for p in mats] if eta else []
        opt.step()
        if eta:
            with torch.no_grad():
                for p, w0, r in zip(mats, antes, raios):
                    u = w0 - p.detach()          # passo do Adam
                    nu = u.norm()
                    if float(nu) == 0.0:
                        p.copy_(w0)
                        continue
                    trial = w0 - eta * r * (u / nu)
                    p.copy_(r * trial / trial.norm())
        tempo_treino += time.perf_counter() - t0
        if passo == PASSOS:
            te = time.perf_counter()
            loss_val = _avaliar(corpo, braco, val)
            tempo_eval += time.perf_counter() - te
    res = {"condicao": braco, "seed": seed, "pai": PAI.get(braco),
           "params": PARAMS,
           "loss_validacao_final": round(loss_val, 4),
           "tempo_treino_s": round(tempo_treino, 2),
           "tempo_eval_s": round(tempo_eval, 2),
           "tokens_total": PASSOS * BATCH * CTX}
    if braco == "MOE_ET":
        ffns = [b.ffn for b in corpo.blocos]
        n = sum(f.stats["n"] for f in ffns)
        passos_et = max(PASSOS - ET_WARMUP, 1)
        res["et"] = {
            "esp_por_token_medio": round(
                sum(f.stats["esp_por_token"] for f in ffns)
                / (len(ffns) * passos_et), 3),
            "overflow_medio": round(
                sum(f.stats["overflow"] for f in ffns) / max(n, 1), 4),
            "util_media": [round(sum(f.stats["util"][e] for f in ffns)
                                 / max(n, 1), 4)
                           for e in range(MOE_E)]}
    if eta:
        desvios = [abs(float(p.detach().norm()) - r) / r
                   for p, r in zip(mats, raios)]
        res["hyperball_desvio_norma_max"] = round(max(desvios), 6)
    return res


def preflight():
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    man = _manifesto(corpus)
    Path("pesquisa-lote1-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} bracos={BRACOS}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto",
                    default="pesquisa-lote1-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "5500"))
    assert seed in SEEDS, f"seed {seed} fora de 5500-5511"
    _, val, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    assert man == _manifesto(corpus), "manifesto diverge"
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    estado = copy.deepcopy(m0.state_dict())
    batches = gerar_batches(seed, modulos["treino"])
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, val, modulos,
                               estado, batches))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
        Path("pesquisa-lote1.json").write_text(json.dumps(
            {"experimento": "PESQUISA-LOTE1-ET-HYPERBALL",
             "seed": seed, "ordem": ordem,
             "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"], "resultados": res},
            indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("pesquisa-lote1.json").write_text(json.dumps(
        {"experimento": "PESQUISA-LOTE1-ET-HYPERBALL", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"tempo={r['tempo_treino_s']}"), flush=True)


if __name__ == "__main__":
    main()
