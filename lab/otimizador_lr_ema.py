"""Otimizador/LR/EMA — screening CPU (preparado 2026-12-25,
NAO publicado nem lancado; nada treinado).

Pergunta: a receita promovida e nGPT-core+MTP (Kaggle, LR 0,004
com warmup100+cosine ate 10%). O instrumento CPU de screening
(21,4M, sprint50) treina essa arquitetura com LR CONSTANTE e sem
media de pesos — ou seja, a forma do schedule nunca foi isolada
em CPU e EMA de pesos (Polyak) nunca foi testada no projeto.
Esta lane isola as duas pecas baratas que faltam, sem repetir o
que ja morreu:

  - Sophia-G: pior loss e +22% tempo (curvatura cara em CPU).
  - Muon (piloto): pior loss, ~3x mais lento.
  - lr2 constante dobrado (fatorial alfa x lr): sem beneficio.
  - nGPT LR alto: 0,008 instavel no longo; 0,016/0,032 NaN.
  Nada aqui sobe o LR "a forca": o unico braco com pico dobrado
  so existe DENTRO de warmup+decay+EMA, e a hipotese e exatamente
  que a estabilizacao destrava o pico que constante/nu nao usava.
  Se divergir, e rejeicao registada, nao retry de parametros.

Bracos (arquitetura identica nGPT+MTP D1 lambda0,3; init e
batches emparelhados; ordem rodada; seeds novas 5400-5411;
900 passos, batch 8, ctx128 byte256, alfa 0,1, AdamW betas
0,9/0,95 wd 0, clip 1,0 — o instrumento do sprint50):

  BASE         pai —    pico 1e-3 constante, sem EMA
  COS          pai BASE warmup 45 + cosine ate 10% do pico
                        (forma da receita Kaggle, escala CPU)
  EMA          pai BASE constante + EMA de pesos decay 0,99
                        desde o passo 100; curva primaria e a
                        dos pesos EMA renormalizados na
                        hiperesfera (media esferica, nao media
                        euclidiana fora da variedade)
  COS_EMA      pai COS  cosine + EMA (EMA acrescenta sobre o
                        decay, ou e redundante com ele?)
  COS_EMA_LR2  pai COS_EMA pico 2e-3 (a estabilizacao destrava
                        pico dobrado?)

Custo honesto: update EMA entra no relogio de treino (tempo_ema_s
registado a parte como diagnostico); avaliacao (incl. troca
raw<->EMA) fora do relogio, como nas lanes anteriores. EMA nao
muda params nem FLOPs de forward/backward: e 1 axpy/passo sobre
os pesos, medido, nao escondido.

Metrica primaria (correcao do hugi 2026-12-25): tempo e
tokens-ate-qualidade (alvo loss_val <= 2,30, interpolado entre
checkpoints a cada 50 passos desde 100), loss final como guarda.
Alvo 2,30 e mais tardio que o 2,40 do sprint50 de proposito:
EMA/decay pagam no troco final, nao no arranque; alvo cedo
mediria sobretudo o warmup. Gates em analisar_otimizador.py.
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

PASSOS, BATCH, CTX = 900, 8, 128
D, CAMADAS, CABECAS, VOCAB = 384, 12, 6, 256
SEEDS = list(range(5400, 5412))
BRACOS = ["BASE", "COS", "EMA", "COS_EMA", "COS_EMA_LR2"]
PAI = {"COS": "BASE", "EMA": "BASE", "COS_EMA": "COS",
       "COS_EMA_LR2": "COS_EMA"}
CONFIG = {
    "BASE":        {"pico": 1e-3, "schedule": "const", "ema": False},
    "COS":         {"pico": 1e-3, "schedule": "cos",   "ema": False},
    "EMA":         {"pico": 1e-3, "schedule": "const", "ema": True},
    "COS_EMA":     {"pico": 1e-3, "schedule": "cos",   "ema": True},
    "COS_EMA_LR2": {"pico": 2e-3, "schedule": "cos",   "ema": True},
}
ALFA = 0.1
WARMUP = 45                 # 5% de 900 (Kaggle: 100/~5000=2%+cos)
LR_MIN_FRAC = 0.10          # cosine ate 10% do pico, como Kaggle
EMA_DECAY = 0.99            # horizonte 100 passos
EMA_INICIO = 100            # shadow nasce copia no passo 100
ALVO_LOSS = 2.30
CHECKPOINTS = list(range(100, PASSOS + 1, 50))
MTP_LAMBDA = 0.3
TOKENS_POR_PASSO = BATCH * CTX


def params_modelo():
    # nGPT 21.408.841 (sprint50) + cabeca MTP LN+Linear sem bias
    return 21_408_841 + 2 * D + D * VOCAB


def lr_no_passo(braco, passo):
    """LR do passo (1-indexado). Puro, testavel sem torch."""
    cfg = CONFIG[braco]
    pico = cfg["pico"]
    if cfg["schedule"] == "const":
        return pico
    if passo <= WARMUP:
        return pico * passo / WARMUP
    prog = (passo - WARMUP) / (PASSOS - WARMUP)
    fator = LR_MIN_FRAC + (1 - LR_MIN_FRAC) * 0.5 * (
        1 + math.cos(math.pi * prog))
    return pico * fator


def ema_horizonte(decay=EMA_DECAY):
    return 1.0 / (1.0 - decay)


def ema_peso_copia_inicial(n_updates, decay=EMA_DECAY):
    """Peso residual da copia do passo EMA_INICIO apos k updates."""
    return decay ** n_updates


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def gerar_batches(seed, modulos_treino):
    """(modulo, offset) alfa 0,1 partilhados; janela CTX+2 bytes."""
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
    """curva: [(passo, tempo_treino_s, loss_val)] ordenada."""
    anterior = None
    for passo, tempo, loss in curva:
        if loss <= alvo:
            if anterior is None:
                p0, t0, frac = 0, 0.0, 1.0
            else:
                p0, t0, l0 = anterior
                frac = (l0 - alvo) / (l0 - loss) if l0 > loss else 1.0
            passo_alvo = p0 + frac * (passo - p0)
            return {"alcancou": True,
                    "passo_alvo": round(passo_alvo, 1),
                    "tokens_ate_alvo": round(passo_alvo * TOKENS_POR_PASSO),
                    "tempo_ate_alvo_s": round(t0 + frac * (tempo - t0), 2)}
        anterior = (passo, tempo, loss)
    return {"alcancou": False, "passo_alvo": None,
            "tokens_ate_alvo": None, "tempo_ate_alvo_s": None}


def _manifesto(corpus):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "pai": PAI, "config": CONFIG, "seeds": SEEDS,
           "alfa": ALFA, "passos": PASSOS, "warmup": WARMUP,
           "lr_min_frac": LR_MIN_FRAC, "ema_decay": EMA_DECAY,
           "ema_inicio": EMA_INICIO, "alvo_loss": ALVO_LOSS,
           "checkpoints": CHECKPOINTS, "params": params_modelo(),
           "mtp_lambda": MTP_LAMBDA}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def construir(estado, seed):
    """nGPT+MTP identico ao braco NGPT_MTP do sprint50."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def norm(x):
        return F.normalize(x, dim=-1)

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
            self.emb = nn.Parameter(torch.empty(VOCAB, D))
            self.pos = nn.Parameter(torch.empty(CTX, D))
            self.blocos = nn.ModuleList(
                BlocoNGPT() for _ in range(CAMADAS))
            self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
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
            h = norm(self.emb[x] + self.pos[:T])
            mascara = torch.triu(
                torch.full((T, T), float("-inf")), 1)
            for bloco in self.blocos:
                h = bloco(h, mascara)
            return self.log_s_z.exp() * (h @ self.emb.t()), h

    torch.manual_seed(seed + 700000)
    modelo = Modelo()
    with torch.no_grad():
        modelo.emb.copy_(estado["emb.weight"])
        modelo.pos.copy_(estado["pos.weight"])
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
    assert n == params_modelo(), (n, params_modelo())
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
    cfg = CONFIG[braco]
    modelo = construir(estado, seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["pico"], betas=(0.9, 0.95),
                            weight_decay=0.0)
    shadow = None
    curva, tempo_treino, tempo_eval, tempo_ema = [], 0.0, 0.0, 0.0
    for passo, lote in enumerate(batches, 1):
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_no_passo(braco, passo)
        xs = [modulos["treino"][m][j:j + CTX + 2] for m, j in lote]
        dados = torch.stack(xs)
        x, y1 = dados[:, :CTX], dados[:, 1:CTX + 1]
        logits, h = modelo(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y1.reshape(-1))
        lg2 = modelo.cabeca_mtp(h)
        y2 = dados[:, 2:CTX + 2]
        loss = loss + MTP_LAMBDA * F.cross_entropy(
            lg2[:, :-1].reshape(-1, VOCAB), y2[:, :-1].reshape(-1))
        assert math.isfinite(loss.item()), \
            f"loss nao finita {braco} passo {passo}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        modelo.renormalizar()
        if cfg["ema"]:
            te = time.perf_counter()
            with torch.no_grad():
                if passo == EMA_INICIO:
                    shadow = [p.detach().clone() for p in params]
                elif passo > EMA_INICIO:
                    for s, p in zip(shadow, params):
                        s.mul_(EMA_DECAY).add_(p.detach(),
                                               alpha=1 - EMA_DECAY)
            tempo_ema += time.perf_counter() - te
        tempo_treino += time.perf_counter() - t0
        if passo in CHECKPOINTS:
            te = time.perf_counter()
            if cfg["ema"] and shadow is not None:
                # curva primaria = pesos EMA projetados de volta
                # na hiperesfera; raw restaurado a seguir
                backup = [p.detach().clone() for p in params]
                with torch.no_grad():
                    for p, s in zip(params, shadow):
                        p.copy_(s)
                modelo.renormalizar()
                loss_val = _avaliar(modelo, val)
                with torch.no_grad():
                    for p, b in zip(params, backup):
                        p.copy_(b)
            else:
                loss_val = _avaliar(modelo, val)
            tempo_eval += time.perf_counter() - te
            curva.append((passo, round(tempo_treino, 2),
                          round(loss_val, 4)))
    te = time.perf_counter()
    loss_raw_final = _avaliar(modelo, val)   # diagnostico EMA vs raw
    tempo_eval += time.perf_counter() - te
    return {"condicao": braco, "seed": seed, "pai": PAI.get(braco),
            "params": params_modelo(),
            "loss_validacao_final": curva[-1][2],
            "loss_raw_final": round(loss_raw_final, 4),
            "curva": [{"passo": p, "tempo_treino_s": t, "loss_val": l}
                      for p, t, l in curva],
            "tempo_treino_s": round(tempo_treino, 2),
            "tempo_ema_s": round(tempo_ema, 2),
            "tempo_eval_s": round(tempo_eval, 2),
            "tokens_total": PASSOS * TOKENS_POR_PASSO,
            "tokens_s": round(PASSOS * TOKENS_POR_PASSO / tempo_treino, 1),
            **ate_alvo(curva)}


def preflight():
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    # sanidade do schedule sem torch: pico e chao onde devem estar
    assert abs(lr_no_passo("COS", WARMUP) - 1e-3) < 1e-12
    assert abs(lr_no_passo("COS", PASSOS) - 1e-4) < 1e-12
    assert lr_no_passo("BASE", 1) == lr_no_passo("BASE", PASSOS)
    man = _manifesto(corpus)
    Path("otimizador-manifesto.json").write_text(json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="otimizador-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "5400"))
    assert seed in SEEDS, f"seed {seed} fora de 5400-5411"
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
        Path("otimizador.json").write_text(json.dumps(
            {"experimento": "OTIMIZADOR-LR-EMA", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("otimizador.json").write_text(json.dumps(
        {"experimento": "OTIMIZADOR-LR-EMA", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"raw={r['loss_raw_final']} "
                 f"tempo={r['tempo_treino_s']} ema={r['tempo_ema_s']} "
                 f"alvo={r['tempo_ate_alvo_s']}"), flush=True)


if __name__ == "__main__":
    main()
