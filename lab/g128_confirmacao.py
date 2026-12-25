"""G128 granularidade fina vs BPE8192-ISO e E4C (2026-12-25).

Preparado, NAO publicado nem treinado. Publicacao futura em lab/,
depende de lab/exp0003.py e lab/bpe8192_confirmacao.py (tokenizador,
sequencias, alvo e schedule da baseline ja publicada).

Pergunta: granularidade fina (128 especialistas pequenos, top-2)
compra qualidade/tempo sobre a baseline nova BPE8192-ISO
(nGPT+MTP, D512/L16/H8, vocab8192, ctx35, FF1792), sem repetir a
receita E64 rejeitada no SCALE-PROBE-01 (overflow 15%, init
assimetrica, wd sobre especialistas, horizonte curto)?

Bracos, mesmo job/seed, ordem rodada, init aninhada simetrica:
  BASE_ISO  denso FF1792. Total 54.590.081.
  E4C       shared1344 + 4 especialistas h112 top-1.
            Largura total FF 1792 (iso-total com a baseline,
            +router = 54.622.849, +0,06%); largura ativa 1456.
  G128      shared1344 + 128 especialistas h56 top-2.
            Largura ativa 1456 (iso-ativo com E4C; compute ativo
            +2,07% so router); largura total FF 8512, total
            165.846.657 (3,04x baseline, declarado).
Baseline ativa FF1792 > MoE 1456 (81,25%): o MoE tem de pagar a
capacidade extra com qualidade/tempo, nao com compute escondido.

Correcoes anti-E64: balanceamento aux-loss-free por bias (sem aux
loss), capacidade 3,0x (batch de tokens pequeno: 280/step; G128
media 4,375 atribuicoes/especialista/camada, cap=14), gate de
overflow <2%, init de FFN virtual unica (baseline = primeiros
1792, E4C reparte 1344:1792, G128 reparte 1344:8512; router E4C =
primeiras 4 linhas do G128), wd=0 em tudo (receita baseline),
600 passos/4800 sequencias como a confirmacao BPE8192.
Seeds novas 6300-6311. Metrica: tempo/bytes-ate loss/byte<=1,85,
diff loss final, overflow/mortos/cobertura. Gates no analisador.
"""
import argparse, bisect, hashlib, json, math, os, random, time
from pathlib import Path

import bpe8192_confirmacao as bpe

D, CAMADAS, CABECAS = bpe.D, bpe.CAMADAS, bpe.CABECAS
VOCAB, CTX = 8192, 35
FF_BASE, SHARED = 1792, 1344
CAP_FATOR, BIAS_GAMMA, BIAS_CLAMP = 3.0, 0.0005, 0.1
SEEDS = list(range(6300, 6312))
BRACOS = ["BASE_ISO", "E4C", "G128"]
# nome: (E, h_exp, K); E=0 denso
CONFIG = {"BASE_ISO": (0, 0, 0), "E4C": (4, 112, 1),
          "G128": (128, 56, 2)}
LARGURA_VIRTUAL = SHARED + 128 * 56  # 8512


def largura_total(braco):
    E, h, _ = CONFIG[braco]
    return FF_BASE if E == 0 else SHARED + E * h


def largura_ativa(braco):
    E, h, K = CONFIG[braco]
    return FF_BASE if E == 0 else SHARED + K * h


def params_modelo(braco):
    E, _, _ = CONFIG[braco]
    W = largura_total(braco)
    emb, pos = VOCAB * D, CTX * D
    # Router tem peso [E,D]; o bias de balanceamento e buffer
    # (register_buffer), nao nn.Parameter, logo nao entra na soma.
    bloco = (4 * D * D + 2 * W * D + W + 2 * D + CABECAS
             + (D * E if E else 0))
    mtp = 2 * D + D * VOCAB
    return emb + pos + CAMADAS * bloco + 1 + mtp


def p_ativo_compute(braco):
    """Params que fazem matmul por token: atencao + FF ativo +
    router + cabecas (emb/MTP). Embedding lookup nao conta."""
    E, _, _ = CONFIG[braco]
    return (CAMADAS * 4 * D * D + CAMADAS * 2 * D * largura_ativa(braco)
            + CAMADAS * D * E + 2 * D * VOCAB)


def capacidade(braco, n_tokens):
    E, _, K = CONFIG[braco]
    if E == 0:
        return None
    return math.ceil(CAP_FATOR * K * n_tokens / E)


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def _manifesto(corpus, merges, bpt):
    man = {"experimento": "G128-CONFIRMACAO-8192ISO",
           "corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "config": {b: {"E": CONFIG[b][0], "h_exp": CONFIG[b][1],
                          "K": CONFIG[b][2],
                          "largura_total": largura_total(b),
                          "largura_ativa": largura_ativa(b)}
                      for b in BRACOS},
           "seeds": SEEDS, "sequencias": bpe.SEQUENCIAS,
           "batch": bpe.BATCH, "passos": bpe.PASSOS,
           "checkpoints_seq": bpe.CHECKPOINT_SEQ, "vocab": VOCAB,
           "ctx": CTX, "d": D, "camadas": CAMADAS,
           "cabecas": CABECAS, "alfa": bpe.ALFA,
           "lr_pico": bpe.LR_PICO, "alvo_loss_byte": bpe.ALVO_LOSS_BYTE,
           "cap_fator": CAP_FATOR, "bias_gamma": BIAS_GAMMA,
           "bias_clamp": BIAS_CLAMP,
           "params": {b: params_modelo(b) for b in BRACOS},
           "p_ativo_compute": {b: p_ativo_compute(b) for b in BRACOS},
           "memoria_treino_B": {b: 16 * params_modelo(b)
                                for b in BRACOS},
           "bytes_por_token_amostra": bpt,
           "mtp_lambda": bpe.MTP_LAMBDA,
           "schedule": "warmup5pct+cosine10pct",
           "merges": [list(p) for p in merges]}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def construir(braco, seed):
    """Init aninhada: FFN virtual [8512,D]/[D,8512] por camada;
    baseline usa 0:1792, shared 0:1344, especialistas fatias
    seguintes. Router E4C = primeiras linhas do G128."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    E, H_EXP, K = CONFIG[braco]
    DH = D // CABECAS

    def norm(x):
        return F.normalize(x, dim=-1)

    def gerar(offset, *shape):
        g = torch.Generator().manual_seed(seed + offset)
        return torch.empty(*shape).normal_(std=0.02, generator=g)

    class MoEFFN(nn.Module):
        def __init__(self, wu_v, wd_v, router_w):
            super().__init__()
            self.wu_s = nn.Parameter(wu_v[:SHARED].clone())
            self.wd_s = nn.Parameter(wd_v[:, :SHARED].clone())
            self.log_s_s = nn.Parameter(torch.full(
                (SHARED,), math.log(math.sqrt(D))))
            esp = wu_v[SHARED:SHARED + E * H_EXP].view(E, H_EXP, D)
            self.wu_e = nn.Parameter(esp.clone())
            esp_d = wd_v[:, SHARED:SHARED + E * H_EXP]
            self.wd_e = nn.Parameter(
                esp_d.view(D, E, H_EXP).permute(1, 0, 2).clone())
            self.log_s_e = nn.Parameter(torch.full(
                (E, H_EXP), math.log(math.sqrt(D))))
            self.router = nn.Parameter(router_w[:E].clone())
            self.register_buffer("bias", torch.zeros(E))
            self.cobertura = torch.zeros(E)
            self.overflow_acum, self.atribuicoes_acum = 0.0, 0
            self.overflow_camada_max = 0.0

        def matrizes(self):
            return [self.wu_s, self.wd_s, self.router]

        def renormalizar(self):
            with torch.no_grad():
                self.wu_s.copy_(norm(self.wu_s))
                self.wd_s.copy_(norm(self.wd_s))
                self.router.copy_(norm(self.router))
                self.wu_e.copy_(norm(self.wu_e))
                # wd por segmento de especialista (declarado):
                self.wd_e.copy_(norm(self.wd_e))

        def forward(self, h, treino=True):
            B, T, _ = h.shape
            N = B * T
            xf = h.reshape(N, D)
            u_s = F.gelu((xf @ self.wu_s.t()) * self.log_s_s.exp())
            saida = u_s @ self.wd_s.t()
            logits = xf @ self.router.t()
            probs = F.softmax(logits, dim=-1)
            topi = (logits + self.bias).topk(K, dim=-1).indices
            pesos = probs.gather(1, topi)
            pesos = pesos / pesos.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                onehot = F.one_hot(topi, E).float().sum(dim=1)
                frac = onehot.mean(dim=0) / K
                if treino:
                    self.cobertura += onehot.sum(dim=0)
                    self.bias += BIAS_GAMMA * torch.sign(1.0 / E - frac)
                    self.bias.clamp_(-BIAS_CLAMP, BIAS_CLAMP)
            tok = torch.arange(N).repeat_interleave(K)
            esp, w = topi.reshape(-1), pesos.reshape(-1)
            ordem = torch.argsort(esp, stable=True)
            esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
            contagens = torch.bincount(esp_s, minlength=E)
            inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                                 contagens.cumsum(0)[:-1]])
            pos = torch.arange(N * K) - inicios[esp_s]
            cap = capacidade(braco, N)
            dentro = pos < cap
            agrupado = xf.new_zeros(E, cap, D)
            agrupado[esp_s[dentro], pos[dentro]] = xf[tok_s[dentro]]
            h_e = F.gelu(torch.bmm(agrupado, self.wu_e.transpose(1, 2))
                         * self.log_s_e.exp().unsqueeze(1))
            y_e = torch.bmm(h_e, self.wd_e.transpose(1, 2))
            roteado = xf.new_zeros(N, D)
            roteado.index_add_(
                0, tok_s[dentro],
                y_e[esp_s[dentro], pos[dentro]] * w_s[dentro].unsqueeze(1))
            if treino:
                ov = float(1 - dentro.float().mean())
                self.overflow_acum += ov * N * K
                self.atribuicoes_acum += N * K
                self.overflow_camada_max = max(
                    self.overflow_camada_max, ov)
            return norm((saida + roteado).view(B, T, D))

    class Bloco(nn.Module):
        def __init__(self, indice):
            super().__init__()
            base = 730000 + indice * 100
            self.wq = nn.Parameter(gerar(base + 1, D, D))
            self.wk = nn.Parameter(gerar(base + 2, D, D))
            self.wv = nn.Parameter(gerar(base + 3, D, D))
            self.wo = nn.Parameter(gerar(base + 4, D, D))
            wu_v = gerar(base + 5, LARGURA_VIRTUAL, D)
            wd_v = gerar(base + 6, D, LARGURA_VIRTUAL)
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(math.sqrt(DH))))
            if E == 0:
                self.wu = nn.Parameter(wu_v[:FF_BASE].clone())
                self.wd = nn.Parameter(wd_v[:, :FF_BASE].clone())
                self.log_s_u = nn.Parameter(torch.full(
                    (FF_BASE,), math.log(math.sqrt(D))))
                self.moe = None
            else:
                router_w = gerar(base + 7, 128, D)
                self.moe = MoEFFN(wu_v, wd_v, router_w)

        def matrizes(self):
            ms = [self.wq, self.wk, self.wv, self.wo]
            return ms + ([self.wu, self.wd] if E == 0
                         else self.moe.matrizes())

        def renormalizar(self):
            with torch.no_grad():
                for w in [self.wq, self.wk, self.wv, self.wo]:
                    w.copy_(norm(w))
                if E == 0:
                    self.wu.copy_(norm(self.wu))
                    self.wd.copy_(norm(self.wd))
                else:
                    self.moe.renormalizar()

        def forward(self, h, mascara, treino=True):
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
            if E == 0:
                u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
                h_m = norm(u @ self.wd.t())
            else:
                h_m = self.moe(h, treino=treino)
            return norm(h + (0.37 * self.a_m.exp()) * (h_m - h))

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Parameter(
                gerar(710000, VOCAB, D).clone())
            self.pos = nn.Parameter(gerar(720000, CTX, D).clone())
            self.blocos = nn.ModuleList(Bloco(i) for i in range(CAMADAS))
            self.log_s_z = nn.Parameter(torch.tensor(math.log(10.0)))
            self.cabeca_mtp = nn.Sequential(
                nn.LayerNorm(D), nn.Linear(D, VOCAB, bias=False))
            with torch.no_grad():
                self.cabeca_mtp[1].weight.copy_(gerar(740000, VOCAB, D))

        def renormalizar(self):
            with torch.no_grad():
                self.emb.copy_(norm(self.emb))
                self.pos.copy_(norm(self.pos))
                for b in self.blocos:
                    b.renormalizar()

        def forward(self, x, treino=True):
            T = x.size(1)
            h = norm(self.emb[x] + self.pos[:T])
            mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
            for bloco in self.blocos:
                h = bloco(h, mascara, treino=treino)
            return self.log_s_z.exp() * (h @ self.emb.t()), h

    modelo = Modelo()
    modelo.renormalizar()
    n = sum(p.numel() for p in modelo.parameters())
    assert n == params_modelo(braco), (braco, n, params_modelo(braco))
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
            logits = modelo(x, treino=False)[0]
            soma += F.cross_entropy(
                logits.reshape(-1, VOCAB), y.reshape(-1),
                reduction="sum").item()
            byt += sum(dados["tam"][int(t)] for t in y.reshape(-1))
    modelo.train()
    return soma / byt


def treinar(braco, seed, dados, sequencias, offsets_val):
    import torch
    import torch.nn.functional as F
    modelo = construir(braco, seed)
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(params, lr=bpe.LR_PICO,
                            betas=(0.9, 0.95), weight_decay=0.0)
    curva, tempo_treino, tempo_eval, bytes_acum = [], 0.0, 0.0, 0
    for passo in range(bpe.PASSOS):
        for g in opt.param_groups:
            g["lr"] = bpe.lr_no_passo(passo)
        lote = sequencias[passo * bpe.BATCH:(passo + 1) * bpe.BATCH]
        t0 = time.perf_counter()
        dados_lote = _montar_lote(lote, dados["treino"])
        x, y1 = dados_lote[:, :CTX], dados_lote[:, 1:CTX + 1]
        logits, h = modelo(x, treino=True)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                               y1.reshape(-1))
        lg2 = modelo.cabeca_mtp(h)
        y2 = dados_lote[:, 2:CTX + 2]
        loss = loss + bpe.MTP_LAMBDA * F.cross_entropy(
            lg2[:, :-1].reshape(-1, VOCAB), y2[:, :-1].reshape(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        modelo.renormalizar()
        tempo_treino += time.perf_counter() - t0
        bytes_acum += sum(dados["tam"][int(t)] for t in y1.reshape(-1))
        seq = (passo + 1) * bpe.BATCH
        if seq in bpe.CHECKPOINT_SEQ:
            te = time.perf_counter()
            loss_byte = _avaliar(modelo, dados, offsets_val)
            tempo_eval += time.perf_counter() - te
            curva.append((seq, round(tempo_treino, 2), bytes_acum,
                          round(loss_byte, 4)))
    te = time.perf_counter()
    loss_repetida = _avaliar(modelo, dados, offsets_val)
    tempo_eval += time.perf_counter() - te
    resultado = {"condicao": braco, "seed": seed, "vocab": VOCAB,
                 "ctx": CTX, "batch": bpe.BATCH,
                 "lr_pico": bpe.LR_PICO, "passos": bpe.PASSOS,
                 "params": params_modelo(braco),
                 "p_ativo_compute": p_ativo_compute(braco),
                 "largura_total": largura_total(braco),
                 "largura_ativa": largura_ativa(braco),
                 "loss_byte_final": curva[-1][3],
                 "loss_repetida": round(loss_repetida, 4),
                 "divergencia_reavaliacao": round(
                     abs(loss_repetida - curva[-1][3]), 6),
                 "curva": [{"seq": s, "tempo_treino_s": t,
                            "bytes_acum": b, "loss_byte": l}
                           for s, t, b, l in curva],
                 "tempo_treino_s": round(tempo_treino, 2),
                 "tempo_eval_s": round(tempo_eval, 2),
                 "bytes_total": bytes_acum,
                 "tokens_total": bpe.SEQUENCIAS * CTX,
                 "tokens_s": round(bpe.SEQUENCIAS * CTX
                                   / tempo_treino, 1),
                 "bytes_s": round(bytes_acum / tempo_treino, 1),
                 **bpe.ate_alvo(curva, CTX)}
    if CONFIG[braco][0] > 0:
        import torch
        moes = [b.moe for b in modelo.blocos]
        cob = torch.stack([m.cobertura for m in moes])
        ov = sum(m.overflow_acum for m in moes) / max(
            1, sum(m.atribuicoes_acum for m in moes))
        resultado["routing"] = {
            "overflow_medio": round(float(ov), 4),
            "overflow_camada_max": round(max(
                m.overflow_camada_max for m in moes), 4),
            "capacidade_por_especialista": capacidade(
                braco, bpe.BATCH * CTX),
            "experts_mortos_frac": round(
                float((cob == 0).float().mean()), 4),
            "cobertura_min_atribuicoes": int(cob.min()),
            "cobertura_media_atribuicoes": round(float(cob.mean()), 1),
            "bias_min": round(min(float(m.bias.min()) for m in moes), 4),
            "bias_max": round(max(float(m.bias.max()) for m in moes), 4)}
    return resultado


def _dados_8192(modulos, merges):
    cod = bpe.Codificador(merges, VOCAB)
    dados = {"tam": bpe.tamanhos_tokens(merges, VOCAB)}
    for split, chave in (("treino", "treino"), ("val", "validacao")):
        dados[split] = {}
        for m, conteudo in modulos[chave].items():
            toks = cod.codificar(bytes(conteudo.tolist()))
            cum, s = [], 0
            for t in toks:
                s += dados["tam"][t]
                cum.append(s)
            dados[split][m] = (toks, cum)
    return dados


def preflight():
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    torch.set_num_threads(2)
    _, _, corpus, modulos = base.carregar_corpus()
    dados_treino = b"".join(bytes(modulos["treino"][m].tolist())
                            for m in sorted(modulos["treino"]))
    merges = bpe.treinar_merges(dados_treino, VOCAB)
    assert len(merges) == VOCAB - 256, f"merges {len(merges)}"
    bpt = round(bpe.bytes_por_token(merges, VOCAB,
                                    dados_treino[:2_000_000]), 4)
    man = _manifesto(corpus, merges, bpt)
    # smoke real: construir + fwd/bwd de cada braco, params assertados
    for braco in BRACOS:
        modelo = construir(braco, SEEDS[0])
        x = torch.randint(VOCAB, (2, CTX))
        logits, _ = modelo(x, treino=True)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB),
                               torch.randint(VOCAB, (2 * CTX,)))
        loss.backward()
        assert math.isfinite(loss.item()), braco
        del modelo
    assert params_modelo("E4C") / params_modelo("BASE_ISO") - 1 < 0.001
    assert largura_ativa("G128") == largura_ativa("E4C")
    Path("g128-confirmacao-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} bpt={bpt} "
          f"params={man['params']} ativo={man['p_ativo_compute']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto",
                    default="g128-confirmacao-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", str(SEEDS[0])))
    assert seed in SEEDS, f"seed {seed} fora de 6300-6311"
    _, _, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    merges = [tuple(p) for p in man["merges"]]
    assert man == _manifesto(corpus, merges,
                             man["bytes_por_token_amostra"]), \
        "manifesto diverge"
    t_tok = time.perf_counter()
    dados = _dados_8192(modulos, merges)
    tokenizacao_s = round(time.perf_counter() - t_tok, 2)
    sequencias = bpe.gerar_sequencias(seed, modulos["treino"])
    rng_val = random.Random(1234)
    nomes_val = sorted(modulos["validacao"])
    offsets_val = [[(m, rng_val.randrange(
        max(1, len(modulos["validacao"][m]) - 512)))
        for m in [rng_val.choice(nomes_val) for _ in range(8)]]
        for _ in range(16)]
    ordem = ordem_bracos(seed)
    res = []

    def gravar():
        Path("g128-confirmacao.json").write_text(json.dumps(
            {"experimento": "G128-CONFIRMACAO-8192ISO", "seed": seed,
             "ordem": ordem, "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"],
             "tokenizacao_s": tokenizacao_s, "resultados": res},
            indent=1))

    for braco in ordem:
        try:
            res.append(treinar(braco, seed, dados, sequencias,
                               offsets_val))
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
                 f"overflow={r.get('routing', {}).get('overflow_medio')}"),
              flush=True)


if __name__ == "__main__":
    main()
