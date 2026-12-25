"""Sprint 50M qualidade-tempo — screening CPU (preparado 2026-12-25,
NAO publicado nem lancado).

Maior prova (hugi, 2026-12-25): modelo 50M funcional em 5h e 10T
em 1 dia. Correcao dele: 1B tokens NAO e obrigacao; acerto e
qualidade igual/melhor dentro do tempo, podendo usar menos tokens.
Logo a metrica deste screening nao e loss a tokens fixos: e
TOKENS-ATE-QUALIDADE e TEMPO-ATE-QUALIDADE (alvo de loss de
validacao pre-registado), com loss final como guarda.

Instrumento: corpo 21,4M CPU (d384 L12 H6 ctx128 byte256, corpus
CPython congelado via lab/exp0003.py) — screening barato antes de
confirmar a 50M/Kaggle. Seeds novas 4900-4911, 900 passos,
batch 8, alfa amostragem 0,1, batches pre-gerados partilhados
entre bracos (dados identicos), init emparelhada, ordem rodada,
avaliacao em janelas fixas a cada 100 passos FORA do relogio de
treino (tempo de avaliacao registado a parte).

Escada de bracos — cada braco muda UMA variavel face ao pai:
  DENSO              controlo classico (21.441.792)
  NGPT               pai DENSO: hiperesfera ELR (medido: -0,1442
                     12/12 a 600 passos; promovido a 50M Kaggle)
  NGPT_MTP           pai NGPT: + cabeca MTP D1 lambda0,3 (receita
                     promovida 50M; CPU mtp2-lambda1 -0,0188)
  NGPT_MTP_SCRATCH   pai NGPT_MTP: + 8 latentes scratchpad (sinal
                     CPU -0,0180 7/12, abaixo do gate; retesta na
                     receita promovida, nao isolado)
  MOE_TOP2           pai DENSO: FFN -> MoE iso-total top2
                     (qualidade -0,045 11/12, tempo 1,056x)
BPE entra na FASE B quando o BPE limpo fechar: vencedor(es) vs
pai em iso-bytes com o vocabulario congelado (ver RELATORIO.md);
nao entra nesta matriz para nao misturar tokenizacao com mecanismo.

Alvo de qualidade: loss_val <= 2,40 (entre o nGPT-elr medido
2,3307 e o denso 2,4749 a 600 passos; alcancavel dentro dos 900
passos sem ser trivial). Tokens/tempo-ate-alvo por interpolacao
linear entre checkpoints; quem nao alcanca fica censurado
(> orcamento) e conta como nao-vitoria na razao penalizada.

Gates (analisar_sprint50.py): braco avanca se, vs o PAI pareado,
razao mediana tempo-ate-alvo <= 0,90 E >=8/12 vitorias de tempo
E loss final nao pior que pai +0,005. Forte: razao <= 0,75.
Produto das razoes da escada estima o ganho rumo aos 2,45x da
prova 50M/5h (extrapolacao declarada, nao prova).
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

PASSOS, BATCH, CTX = 900, 8, 128
D, CAMADAS, CABECAS, VOCAB = 384, 12, 6, 256
SEEDS = list(range(4900, 4912))
BRACOS = ["DENSO", "NGPT", "NGPT_MTP", "NGPT_MTP_SCRATCH", "MOE_TOP2"]
PAI = {"NGPT": "DENSO", "NGPT_MTP": "NGPT",
       "NGPT_MTP_SCRATCH": "NGPT_MTP", "MOE_TOP2": "DENSO"}
ALFA, LR = 0.1, 1e-3
ALVO_LOSS = 2.40
CHECKPOINTS = list(range(100, PASSOS + 1, 100))
N_SCRATCH = 8
MTP_LAMBDA = 0.3
MOE_E, MOE_SHARED, MOE_EXP, MOE_K = 4, 512, 255, 2
TOKENS_POR_PASSO = BATCH * CTX


def params_braco(braco):
    denso = 21_441_792
    ngpt = 21_408_841
    cabeca_mtp = 2 * D + D * VOCAB          # LN + Linear sem bias
    scratch = 2 * N_SCRATCH * D             # latentes + posicoes
    return {"DENSO": denso, "MOE_TOP2": denso, "NGPT": ngpt,
            "NGPT_MTP": ngpt + cabeca_mtp,
            "NGPT_MTP_SCRATCH": ngpt + cabeca_mtp + scratch}[braco]


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def gerar_batches(seed, modulos_treino):
    """(modulo, offset) alfa 0,1 partilhados; janela CTX+2 bytes
    (entrada CTX, alvo t+1 e alvo MTP t+2)."""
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
            j = rng.randrange(tamanhos[i] - CTX - 2)
            lote.append((nomes[i], j))
        batches.append(lote)
    return batches


def ate_alvo(curva, alvo=ALVO_LOSS):
    """curva: [(passo, tempo_treino_s, loss_val)] ordenada.
    Devolve tokens/tempo interpolados ate loss<=alvo, ou censurado."""
    anterior = None
    for passo, tempo, loss in curva:
        if loss <= alvo:
            if anterior is None:
                frac = 1.0
                p0, t0 = 0, 0.0
            else:
                p0, t0, l0 = anterior
                frac = (l0 - alvo) / (l0 - loss) if l0 > loss else 1.0
            passo_alvo = p0 + frac * (passo - p0)
            return {"alcancou": True,
                    "passo_alvo": round(passo_alvo, 1),
                    "tokens_ate_alvo": round(passo_alvo * TOKENS_POR_PASSO),
                    "tempo_ate_alvo_s": round(
                        t0 + frac * (tempo - t0), 2)}
        anterior = (passo, tempo, loss)
    return {"alcancou": False, "passo_alvo": None,
            "tokens_ate_alvo": None, "tempo_ate_alvo_s": None}


def _manifesto(corpus):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "pai": PAI, "seeds": SEEDS, "alfa": ALFA, "lr": LR,
           "passos": PASSOS, "alvo_loss": ALVO_LOSS,
           "checkpoints": CHECKPOINTS,
           "params": {b: params_braco(b) for b in BRACOS},
           "n_scratch": N_SCRATCH, "mtp_lambda": MTP_LAMBDA,
           "moe": {"E": MOE_E, "shared": MOE_SHARED,
                   "exp": MOE_EXP, "k": MOE_K}}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def construir(braco, estado, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base

    def norm(x):
        return F.normalize(x, dim=-1)

    class MoEFFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(D, MOE_E)
            self.shared1 = nn.Linear(D, MOE_SHARED)
            self.shared2 = nn.Linear(MOE_SHARED, D)
            self.w1 = nn.Parameter(torch.empty(MOE_E, D, MOE_EXP))
            self.b1 = nn.Parameter(torch.zeros(MOE_E, MOE_EXP))
            self.w2 = nn.Parameter(torch.empty(MOE_E, MOE_EXP, D))
            self.b2 = nn.Parameter(torch.zeros(MOE_E, D))
            nn.init.normal_(self.w1, std=0.02)
            nn.init.normal_(self.w2, std=0.02)
            self.overflow = 0.0

        def forward(self, x):
            B, T, d = x.shape
            N, E, k = B * T, MOE_E, MOE_K
            xf = x.reshape(N, d)
            probs = F.softmax(self.router(xf), dim=-1)
            topv, topi = probs.topk(k, dim=-1)
            pesos = topv / topv.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                frac = F.one_hot(topi, E).float().sum(dim=1).mean(dim=0) / k
            aux = E * (frac.detach() * probs.mean(dim=0)).sum()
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
            h = F.gelu(torch.bmm(agrupado, self.w1) + self.b1.unsqueeze(1))
            y = torch.bmm(h, self.w2) + self.b2.unsqueeze(1)
            saida = xf.new_zeros(N, d)
            saida.index_add_(
                0, tok_s[dentro],
                y[esp_s[dentro], pos[dentro]] * w_s[dentro].unsqueeze(1))
            saida = saida + self.shared2(F.gelu(self.shared1(xf)))
            self.overflow = float(1 - dentro.float().mean())
            return saida.reshape(B, T, d), 0.01 * aux

    class BlocoMoE(nn.Module):
        def __init__(self, bloco_denso):
            super().__init__()
            self.ln1, self.ln2 = bloco_denso.ln1, bloco_denso.ln2
            self.atn = bloco_denso.atn
            self.ffn = MoEFFN()

        def forward(self, x, mascara):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            y, aux = self.ffn(self.ln2(x))
            return x + y, aux

    DH = D // CABECAS

    class BlocoNGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = nn.Parameter(torch.empty(D, D))
            self.wk = nn.Parameter(torch.empty(D, D))
            self.wv = nn.Parameter(torch.empty(D, D))
            self.wo = nn.Parameter(torch.empty(D, D))
            self.wu = nn.Parameter(torch.empty(4 * D, D))
            self.wd = nn.Parameter(torch.empty(D, 4 * D))
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(math.sqrt(DH))))
            self.log_s_u = nn.Parameter(
                torch.full((4 * D,), math.log(math.sqrt(D))))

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
            self.ngpt = braco.startswith("NGPT")
            self.scratch_on = braco == "NGPT_MTP_SCRATCH"
            if self.ngpt:
                self.emb = nn.Parameter(torch.empty(VOCAB, D))
                self.pos = nn.Parameter(torch.empty(
                    CTX + (N_SCRATCH if self.scratch_on else 0), D))
                self.blocos = nn.ModuleList(
                    BlocoNGPT() for _ in range(CAMADAS))
                self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
                if self.scratch_on:
                    self.scratch = nn.Parameter(
                        torch.randn(N_SCRATCH, D) * 0.02)
            else:
                self.corpo = base.Transformer(D, CAMADAS, CABECAS, CTX)
                self.corpo.load_state_dict(copy.deepcopy(estado))
                if braco == "MOE_TOP2":
                    torch.manual_seed(seed + 555)
                    blocos = nn.ModuleList()
                    for bloco in self.corpo.blocos:
                        bm = BlocoMoE(bloco)
                        w_up = bloco.mlp[0].weight.detach()
                        b_up = bloco.mlp[0].bias.detach()
                        w_dn = bloco.mlp[2].weight.detach()
                        b_dn = bloco.mlp[2].bias.detach()
                        with torch.no_grad():
                            bm.ffn.shared1.weight.copy_(w_up[:MOE_SHARED])
                            bm.ffn.shared1.bias.copy_(b_up[:MOE_SHARED])
                            bm.ffn.shared2.weight.copy_(
                                w_dn[:, :MOE_SHARED])
                            bm.ffn.shared2.bias.copy_(b_dn)
                            for e in range(MOE_E):
                                s = MOE_SHARED + e * MOE_EXP
                                bm.ffn.w1[e].copy_(
                                    w_up[s:s + MOE_EXP].t())
                                bm.ffn.b1[e].copy_(b_up[s:s + MOE_EXP])
                                bm.ffn.w2[e].copy_(
                                    w_dn[:, s:s + MOE_EXP].t())
                                bm.ffn.b2[e].zero_()
                            nn.init.normal_(bm.ffn.router.weight, std=0.02)
                            nn.init.zeros_(bm.ffn.router.bias)
                        blocos.append(bm)
                    self.corpo.blocos = blocos
            if braco in ("NGPT_MTP", "NGPT_MTP_SCRATCH"):
                torch.manual_seed(seed + 777)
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
            if not self.ngpt:
                if braco == "DENSO":
                    mascara = torch.triu(
                        torch.full((T, T), float("-inf")), 1)
                    h = self.corpo.emb(x) + self.corpo.pos(
                        torch.arange(T))
                    for bloco in self.corpo.blocos:
                        h = bloco(h, mascara)
                    h = self.corpo.ln_f(h)
                    return self.corpo.saida(h), h, 0.0
                mascara = torch.triu(
                    torch.full((T, T), float("-inf")), 1)
                h = self.corpo.emb(x) + self.corpo.pos(torch.arange(T))
                aux = 0.0
                for bloco in self.corpo.blocos:
                    h, a = bloco(h, mascara)
                    aux = aux + a
                h = self.corpo.ln_f(h)
                return self.corpo.saida(h), h, aux / CAMADAS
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
            return self.log_s_z.exp() * (h @ self.emb.t()), h, 0.0

    torch.manual_seed(seed + 700000)
    modelo = Modelo()
    if modelo.ngpt:
        with torch.no_grad():
            modelo.emb.copy_(estado["emb.weight"])
            modelo.pos[:CTX].copy_(estado["pos.weight"])
            if modelo.scratch_on:
                modelo.pos[CTX:].copy_(estado["pos.weight"][:N_SCRATCH])
            for i, bloco in enumerate(modelo.blocos):
                p = f"blocos.{i}."
                w_qkv = estado[p + "atn.in_proj_weight"]
                bloco.wq.copy_(w_qkv[:D])
                bloco.wk.copy_(w_qkv[D:2 * D])
                bloco.wv.copy_(w_qkv[2 * D:])
                bloco.wo.copy_(estado[p + "atn.out_proj.weight"])
                bloco.wu.copy_(estado[p + "mlp.0.weight"])
                bloco.wd.copy_(estado[p + "mlp.2.weight"])
        modelo.renormalizar()
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_braco(braco), (braco, n, params_braco(braco))
    return modelo


def _avaliar(modelo, val):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    modelo.eval()
    gerador = torch.Generator().manual_seed(1234)
    perdas = []
    with torch.no_grad():
        for _ in range(16):
            x, y = base.lote(val, BATCH, CTX, gerador)
            perdas.append(F.cross_entropy(
                modelo(x)[0].reshape(-1, VOCAB), y.reshape(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def treinar(braco, seed, val, modulos, estado, batches):
    import torch
    import torch.nn.functional as F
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
    curva, tempo_treino, tempo_eval = [], 0.0, 0.0
    for passo, lote in enumerate(batches, 1):
        t0 = time.perf_counter()
        xs = []
        for m, j in lote:
            xs.append(modulos["treino"][m][j:j + CTX + 2])
        dados = torch.stack(xs)
        x = dados[:, :CTX]
        y1 = dados[:, 1:CTX + 1]
        logits, h, aux = modelo(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y1.reshape(-1))
        if hasattr(modelo, "cabeca_mtp"):
            lg2 = modelo.cabeca_mtp(h)
            y2 = dados[:, 2:CTX + 2]
            loss = loss + MTP_LAMBDA * F.cross_entropy(
                lg2[:, :-1].reshape(-1, VOCAB), y2[:, :-1].reshape(-1))
        if not isinstance(aux, float):
            loss = loss + aux
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if modelo.ngpt:
            modelo.renormalizar()
        tempo_treino += time.perf_counter() - t0
        if passo in CHECKPOINTS:
            te = time.perf_counter()
            loss_val = _avaliar(modelo, val)
            tempo_eval += time.perf_counter() - te
            curva.append((passo, round(tempo_treino, 2),
                          round(loss_val, 4)))
    alvo = ate_alvo(curva)
    return {"condicao": braco, "seed": seed, "pai": PAI.get(braco),
            "params": params_braco(braco),
            "loss_validacao_final": curva[-1][2],
            "curva": [{"passo": p, "tempo_treino_s": t, "loss_val": l}
                      for p, t, l in curva],
            "tempo_treino_s": round(tempo_treino, 2),
            "tempo_eval_s": round(tempo_eval, 2),
            "tokens_total": PASSOS * TOKENS_POR_PASSO,
            "tokens_s": round(PASSOS * TOKENS_POR_PASSO / tempo_treino, 1),
            **alvo}


def preflight():
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    man = _manifesto(corpus)
    Path("sprint50-manifesto.json").write_text(json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="sprint50-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "4900"))
    assert seed in SEEDS, f"seed {seed} fora de 4900-4911"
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
            res.append(treinar(braco, seed, val, modulos, estado, batches))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
        Path("sprint50.json").write_text(json.dumps(
            {"experimento": "SPRINT-50M-QUALIDADE-TEMPO", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("sprint50.json").write_text(json.dumps(
        {"experimento": "SPRINT-50M-QUALIDADE-TEMPO", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"tempo={r['tempo_treino_s']} "
                 f"alvo={r['tempo_ate_alvo_s']}"), flush=True)


if __name__ == "__main__":
    main()
