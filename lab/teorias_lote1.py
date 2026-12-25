"""Teorias lote 1 (barato) — T02/T01/T04 screening CPU
(preparado 2026-12-25, NAO publicado nem lancado).

Origem: teorias-novas-2026-12-25/RELATORIO.md, ordem de execucao
sugerida n.1 (lote barato CPU: T02, T01, T04, mesma infraestrutura,
bracos separados). Gates do relatorio, sem afrouxar.

NAO duplica a lane mais-testes/otimizador-lr-ema (EMA decay 0,99
desde o passo 100, schedules const/cosine, LR2): aqui T01 e SWA
(media uniforme da cauda) + EMA 0,995 como dose-resposta, avaliados
DENTRO do treino BASE (mesmos pesos, mesmos batches — pareado
perfeito e sem pagar 2 treinos extra). O custo da media entra no
relogio e e registado a parte (tempo_media_s); o tempo do BASE
para comparacao com T02 e corrigido desse custo.

Bracos (5 treinos/seed; instrumento 21,4M CPU d384 L12 H6 ctx128
byte256, corpus CPython congelado via lab/exp0003.py, seeds novas
5400-5411, 600 passos, batch 8, alfa amostragem 0,1, AdamW lr1e-3
constante, init emparelhada, batches partilhados, ordem rodada,
avaliacao a cada 100 passos fora do relogio):
  BASE        denso; regista curva raw + SWA + EMA995 (T01)
  T02_L1      pai BASE: repeso tokens w=1/(1+loss_token/1),
              normalizado no batch; loss reportada SEM repeso
  T02_L2      pai BASE: idem L0=2
  MOE_AUX     MoE top2 iso-total, aux Switch 0,01 (pai do T04)
  MOE_AUXFREE pai MOE_AUX: sem aux loss; bias por expert so na
              SELECAO top-k (pesos de combinacao vem das probs
              sem bias), bias += gamma*sign(alvo-carga) por passo,
              gamma=0,0005, clamp +-0,1 (estilo DeepSeek)

T01: SWA = media uniforme de snapshots nos passos 300,325,...,600
(13 snapshots, cauda metade do treino). EMA995: shadow nasce copia
no passo 100, decay 0,995 (horizonte 200 passos). Avaliacao dos
tres pesos (raw/SWA/EMA995) nos checkpoints >=300 e no fim.

Metricas extra registadas: T02 peso medio/minimo e ESS/N medio
(ultimos 100 passos) e loss treino sem repeso; T04 carga por
expert (janela final), max/min, overflow medio, gama do bias.
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

PASSOS, BATCH, CTX = 600, 8, 128
D, CAMADAS, CABECAS, VOCAB = 384, 12, 6, 256
SEEDS = list(range(5400, 5412))
BRACOS = ["BASE", "T02_L1", "T02_L2", "MOE_AUX", "MOE_AUXFREE"]
PAI = {"T02_L1": "BASE", "T02_L2": "BASE", "MOE_AUXFREE": "MOE_AUX"}
ALFA, LR = 0.1, 1e-3
CHECKPOINTS = list(range(100, PASSOS + 1, 100))
L0 = {"T02_L1": 1.0, "T02_L2": 2.0}
SWA_INICIO, SWA_CADA = 300, 25
EMA_DECAY, EMA_INICIO = 0.995, 100
MOE_E, MOE_SHARED, MOE_EXP, MOE_K = 4, 512, 255, 2
MOE_AUX_COEF = 0.01
BIAS_GAMMA, BIAS_CLAMP = 0.0005, 0.1
CAP_MULT = 1.5
TOKENS_POR_PASSO = BATCH * CTX


def params_braco(braco):
    return 21_441_792  # denso e MoE iso-total (construcao sprint50)


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def peso_token(loss_token, l0):
    return 1.0 / (1.0 + loss_token / l0)


def ess_razao(pesos):
    """Effective sample size / N dos pesos (lista de floats)."""
    s = sum(pesos)
    sq = sum(p * p for p in pesos)
    return (s * s / sq) / len(pesos) if sq > 0 else 0.0


def bias_update(bias, carga, gamma=BIAS_GAMMA, clamp=BIAS_CLAMP):
    """bias/carga: listas por expert. Sobe bias de quem tem carga
    abaixo do alvo 1/E, desce o de quem esta acima (passo fixo)."""
    alvo = 1.0 / len(bias)
    out = []
    for b, c in zip(bias, carga):
        passo = gamma if c < alvo else (-gamma if c > alvo else 0.0)
        out.append(max(-clamp, min(clamp, b + passo)))
    return out


def swa_snapshots():
    return list(range(SWA_INICIO, PASSOS + 1, SWA_CADA))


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
           "pai": PAI, "seeds": SEEDS, "alfa": ALFA, "lr": LR,
           "passos": PASSOS, "checkpoints": CHECKPOINTS,
           "params": {b: params_braco(b) for b in BRACOS},
           "t02_l0": L0, "swa": {"inicio": SWA_INICIO, "cada": SWA_CADA,
                                 "snapshots": swa_snapshots()},
           "ema": {"decay": EMA_DECAY, "inicio": EMA_INICIO},
           "moe": {"E": MOE_E, "shared": MOE_SHARED, "exp": MOE_EXP,
                   "k": MOE_K, "aux_coef": MOE_AUX_COEF,
                   "bias_gamma": BIAS_GAMMA, "bias_clamp": BIAS_CLAMP,
                   "cap_mult": CAP_MULT}}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def construir(braco, estado, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base

    class MoEFFN(nn.Module):
        def __init__(self, auxfree):
            super().__init__()
            self.auxfree = auxfree
            self.router = nn.Linear(D, MOE_E)
            self.shared1 = nn.Linear(D, MOE_SHARED)
            self.shared2 = nn.Linear(MOE_SHARED, D)
            self.w1 = nn.Parameter(torch.empty(MOE_E, D, MOE_EXP))
            self.b1 = nn.Parameter(torch.zeros(MOE_E, MOE_EXP))
            self.w2 = nn.Parameter(torch.empty(MOE_E, MOE_EXP, D))
            self.b2 = nn.Parameter(torch.zeros(MOE_E, D))
            nn.init.normal_(self.w1, std=0.02)
            nn.init.normal_(self.w2, std=0.02)
            self.register_buffer("bias", torch.zeros(MOE_E))
            self.overflow = 0.0
            self.carga = [1.0 / MOE_E] * MOE_E

        def forward(self, x):
            B, T, d = x.shape
            N, E, k = B * T, MOE_E, MOE_K
            xf = x.reshape(N, d)
            probs = F.softmax(self.router(xf), dim=-1)
            # T04: bias entra SO na selecao; pesos de combinacao
            # vem das probs originais (sem bias).
            scores = probs + self.bias if self.auxfree else probs
            topi = scores.topk(k, dim=-1).indices
            topv = probs.gather(1, topi)
            pesos = topv / topv.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                frac = F.one_hot(topi, E).float().sum(dim=1).mean(dim=0) / k
                self.carga = [float(v) for v in frac]
            if self.auxfree:
                aux = xf.new_zeros(())
            else:
                aux = MOE_AUX_COEF * E * \
                    (frac.detach() * probs.mean(dim=0)).sum()
            tok = torch.arange(N).repeat_interleave(k)
            esp, w = topi.reshape(-1), pesos.reshape(-1)
            ordem = torch.argsort(esp, stable=True)
            esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
            contagens = torch.bincount(esp_s, minlength=E)
            inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                                 contagens.cumsum(0)[:-1]])
            pos = torch.arange(N * k) - inicios[esp_s]
            cap = math.ceil(CAP_MULT * k * N / E)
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
            return saida.reshape(B, T, d), aux

        @torch.no_grad()
        def atualizar_bias(self):
            if not self.auxfree:
                return
            novo = bias_update([float(v) for v in self.bias], self.carga)
            self.bias.copy_(torch.tensor(novo))

    class BlocoMoE(nn.Module):
        def __init__(self, bloco_denso, auxfree):
            super().__init__()
            self.ln1, self.ln2 = bloco_denso.ln1, bloco_denso.ln2
            self.atn = bloco_denso.atn
            self.ffn = MoEFFN(auxfree)

        def forward(self, x, mascara):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            y, aux = self.ffn(self.ln2(x))
            return x + y, aux

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.corpo = base.Transformer(D, CAMADAS, CABECAS, CTX)
            self.corpo.load_state_dict(copy.deepcopy(estado))
            self.moe = braco.startswith("MOE")
            if self.moe:
                torch.manual_seed(seed + 555)
                blocos = nn.ModuleList()
                for bloco in self.corpo.blocos:
                    bm = BlocoMoE(bloco, braco == "MOE_AUXFREE")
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
                self.corpo.blocos = blocos

        def forward(self, x):
            T = x.size(1)
            mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
            h = self.corpo.emb(x) + self.corpo.pos(torch.arange(T))
            aux = 0.0
            for bloco in self.corpo.blocos:
                if self.moe:
                    h, a = bloco(h, mascara)
                    aux = aux + a
                else:
                    h = bloco(h, mascara)
            h = self.corpo.ln_f(h)
            return self.corpo.saida(h), aux / CAMADAS if self.moe else 0.0

    torch.manual_seed(seed + 700000)
    modelo = Modelo()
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


def _avaliar_com_pesos(modelo, val, pesos):
    """Troca pesos (lista de tensores), avalia, repoe. Fora do relogio."""
    import torch
    params = list(modelo.parameters())
    backup = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, w in zip(params, pesos):
            p.copy_(w)
    loss = _avaliar(modelo, val)
    with torch.no_grad():
        for p, w in zip(params, backup):
            p.copy_(w)
    return loss


def treinar(braco, seed, val, modulos, estado, batches):
    import torch
    import torch.nn.functional as F
    modelo = construir(braco, estado, seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2],
          "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2],
          "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    eh_base = braco == "BASE"
    swa_soma, swa_n = None, 0
    ema_shadow = None
    curva, curva_swa, curva_ema = [], [], []
    tempo_treino, tempo_eval, tempo_media = 0.0, 0.0, 0.0
    stats_t02, stats_moe = [], []
    for passo, lote in enumerate(batches, 1):
        t0 = time.perf_counter()
        xs = [modulos["treino"][m][j:j + CTX + 1] for m, j in lote]
        dados = torch.stack(xs)
        x, y = dados[:, :CTX], dados[:, 1:CTX + 1]
        logits, aux = modelo(x)
        if braco in L0:
            por_token = F.cross_entropy(
                logits.reshape(-1, VOCAB), y.reshape(-1), reduction="none")
            w = 1.0 / (1.0 + por_token.detach() / L0[braco])
            loss = (w * por_token).sum() / w.sum()
            if passo > PASSOS - 100:
                stats_t02.append({
                    "loss_sem_repeso": round(float(por_token.mean()), 4),
                    "peso_medio": round(float(w.mean()), 4),
                    "peso_min": round(float(w.min()), 4),
                    "ess_razao": round(ess_razao(
                        [float(v) for v in w]), 4)})
        else:
            loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                                   y.reshape(-1))
        if not isinstance(aux, float):
            loss = loss + aux
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if modelo.moe:
            for bloco in modelo.corpo.blocos:
                bloco.ffn.atualizar_bias()
            if passo > PASSOS - 100:
                stats_moe.append({
                    "carga": [[round(v, 4) for v in b.ffn.carga]
                              for b in modelo.corpo.blocos],
                    "overflow": round(sum(
                        b.ffn.overflow
                        for b in modelo.corpo.blocos) / CAMADAS, 4)})
        if eh_base:
            tm = time.perf_counter()
            if passo == EMA_INICIO:
                ema_shadow = [p.detach().clone() for p in params]
            elif passo > EMA_INICIO:
                with torch.no_grad():
                    for s, p in zip(ema_shadow, params):
                        s.mul_(EMA_DECAY).add_(p.detach(),
                                               alpha=1 - EMA_DECAY)
            if passo in swa_snapshots():
                with torch.no_grad():
                    if swa_soma is None:
                        swa_soma = [p.detach().clone() for p in params]
                    else:
                        for s, p in zip(swa_soma, params):
                            s.add_(p.detach())
                swa_n += 1
            tempo_media += time.perf_counter() - tm
        tempo_treino += time.perf_counter() - t0
        if passo in CHECKPOINTS:
            te = time.perf_counter()
            curva.append((passo, round(tempo_treino, 2),
                          round(_avaliar(modelo, val), 4)))
            if eh_base and passo >= SWA_INICIO:
                swa_pesos = [s / swa_n for s in swa_soma]
                curva_swa.append((passo, round(
                    _avaliar_com_pesos(modelo, val, swa_pesos), 4)))
                curva_ema.append((passo, round(
                    _avaliar_com_pesos(modelo, val, ema_shadow), 4)))
            tempo_eval += time.perf_counter() - te
    res = {"condicao": braco, "seed": seed, "pai": PAI.get(braco),
           "params": params_braco(braco),
           "loss_validacao_final": curva[-1][2],
           "curva": [{"passo": p, "tempo_treino_s": t, "loss_val": l}
                     for p, t, l in curva],
           "tempo_treino_s": round(tempo_treino, 2),
           "tempo_sem_media_s": round(tempo_treino - tempo_media, 2),
           "tempo_media_s": round(tempo_media, 2),
           "tempo_eval_s": round(tempo_eval, 2),
           "tokens_total": PASSOS * TOKENS_POR_PASSO,
           "tokens_s": round(PASSOS * TOKENS_POR_PASSO
                             / max(tempo_treino - tempo_media, 1e-9), 1)}
    if eh_base:
        res["t01"] = {
            "loss_raw_final": curva[-1][2],
            "loss_swa_final": curva_swa[-1][1],
            "loss_ema995_final": curva_ema[-1][1],
            "swa_snapshots": swa_n,
            "curva_swa": curva_swa, "curva_ema995": curva_ema,
            "overhead_media_razao": round(
                tempo_media / max(tempo_treino, 1e-9), 4)}
    if stats_t02:
        res["t02"] = {k: round(sum(s[k] for s in stats_t02)
                               / len(stats_t02), 4)
                      for k in stats_t02[0]}
    if stats_moe:
        carga_media = [sum(s["carga"][c][e] for s in stats_moe)
                       / len(stats_moe)
                       for c in range(CAMADAS) for e in range(MOE_E)]
        por_camada = [carga_media[c * MOE_E:(c + 1) * MOE_E]
                      for c in range(CAMADAS)]
        res["t04"] = {
            "carga_media_por_camada": [[round(v, 4) for v in c]
                                       for c in por_camada],
            "carga_max_min_pior_camada": round(max(
                max(c) / max(min(c), 1e-9) for c in por_camada), 3),
            "overflow_medio": round(sum(s["overflow"] for s in stats_moe)
                                    / len(stats_moe), 4)}
        if braco == "MOE_AUXFREE":
            biases = [[round(float(v), 4) for v in b.ffn.bias]
                      for b in modelo.corpo.blocos]
            res["t04"]["bias_final_por_camada"] = biases
            res["t04"]["bias_gama"] = round(
                max(max(b) for b in biases)
                - min(min(b) for b in biases), 4)
    return res


def preflight():
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    man = _manifesto(corpus)
    Path("teorias-lote1-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="teorias-lote1-manifesto.json")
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
        Path("teorias-lote1.json").write_text(json.dumps(
            {"experimento": "TEORIAS-LOTE1-T02-T01-T04", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("teorias-lote1.json").write_text(json.dumps(
        {"experimento": "TEORIAS-LOTE1-T02-T01-T04", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"tempo={r['tempo_treino_s']}"), flush=True)


if __name__ == "__main__":
    main()
