"""Confirmacao honesta token merging causal, preparada 2026-12-26,
NAO publicado nem lancado.

Auditoria lote2 run51843962664: MERGE_SIM25 diff -1,6488 e placebo
MERGE_RAND25 -1,5904 vs BASE. Causa: mascara superior anti-causal
(proibido = pos_j < pos_i bloqueava o passado e permitia o futuro;
a posicao t via o byte t+1, o seu alvo). Resultado do lote2 para
merge esta MORTO como evidencia. Objetivo/bytes/contexto/avaliacao
eram comparaveis (CE nas 128 posicoes byte, mesmos batches BASE,
mesma avaliacao, iso-params); o vazamento era so a mascara, mais
canal residual de selecao: topk global de similaridade e destino
da posicao par dependem de bytes futuros.

Bracos: BASE; MERGE_RAND25 placebo (mascara corrigida, selecao
aleatoria independente do conteudo); MERGE_SIM25 replicacao com
mascara corrigida mas selecao global nao-causal (teto sinal, nunca
promove); MERGE_SIM_CAUSAL selecao sequencial com orcamento usando
proxy cos(h_par, h_anterior), decisao do par i so com bytes <=2i.
Seeds novas 6700-6711, instrumento 21,4M ctx128 byte, 600 passos,
alvo loss_val<=2,50. Preflight com sonda causal: perturbar futuro
nao pode mudar logits passados em BASE/RAND/CAUSAL."""
import argparse, copy, hashlib, json, math, os, random, time
from collections import Counter
from pathlib import Path

PASSOS, BATCH, CTX = 600, 8, 128
D, CAMADAS, CABECAS, VOCAB = 384, 12, 6, 256
SEEDS = list(range(6700, 6712))
BRACOS = ["BASE", "MERGE_RAND25", "MERGE_SIM25",
          "MERGE_SIM_CAUSAL"]
PAI = {"MERGE_RAND25": "BASE", "MERGE_SIM25": "BASE",
       "MERGE_SIM_CAUSAL": "BASE"}
ALFA, LR = 0.1, 1e-3
CHECKPOINTS = list(range(50, PASSOS + 1, 50))
ALVO_LOSS = 2.50
POOL, SELECIONAR = 9600, PASSOS * BATCH
SHINGLE = 8
MINHASH_N, LSH_BANDAS = 32, 8
DEDUP_LIMIARES = [0.80, 0.90, 1.01]
SIMHASH_BITS, DIV_BUCKET_BITS = 16, 8
MERGE_CAMADA, MERGE_PARES = 6, 32
TOPK_FRAC = 0.5
TOKENS_POR_PASSO = BATCH * CTX
_MASCARA64 = (1 << 64) - 1
_MH_A = [((i * 2654435761 + 12345) | 1) & _MASCARA64
         for i in range(MINHASH_N)]
_MH_B = [(i * 40503 + 6789) & _MASCARA64 for i in range(MINHASH_N)]


def params_braco(braco):
    return 21_441_792  # todos iso-total (merge/ffn nao mudam params)


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


# ------------------------------------------------------------- dados
def gerar_pool(seed, modulos_treino):
    nomes = sorted(modulos_treino)
    tamanhos = [len(modulos_treino[m]) for m in nomes]
    w = [t ** ALFA for t in tamanhos]
    tot = sum(w)
    cum, s = [], 0.0
    for x in w:
        s += x / tot
        cum.append(s)
    cum[-1] = 1.0
    rng = random.Random(seed + 620000)
    pool = []
    for _ in range(POOL):
        u = rng.random()
        i = next(k for k, c in enumerate(cum) if u <= c)
        j = rng.randrange(tamanhos[i] - CTX - 1)
        pool.append((nomes[i], j))
    return pool


def canonizar(janela):
    """bytes -> bytes canonicos: sem whitespace/comentarios, conteudo
    de strings mascarado ('S'), sequencias de digitos -> '#'."""
    out = bytearray()
    i, n = 0, len(janela)
    while i < n:
        c = janela[i]
        if c in (9, 10, 13, 32):
            i += 1
        elif c == 35:  # comentario ate fim de linha
            while i < n and janela[i] != 10:
                i += 1
        elif c in (34, 39):  # string simples/dupla
            out.append(c)
            out.append(83)  # 'S'
            i += 1
            while i < n and janela[i] != c:
                if janela[i] == 92:
                    i += 1
                i += 1
            if i < n:
                out.append(c)
                i += 1
        elif 48 <= c <= 57:
            out.append(35)
            while i < n and 48 <= janela[i] <= 57:
                i += 1
        else:
            out.append(c)
            i += 1
    return bytes(out)


def shingles(canonico, tamanho=SHINGLE):
    if len(canonico) < tamanho:
        return {int.from_bytes(
            hashlib.blake2b(canonico, digest_size=8).digest(), "little")}
    out = set()
    for i in range(len(canonico) - tamanho + 1):
        out.add(int.from_bytes(hashlib.blake2b(
            canonico[i:i + tamanho], digest_size=8).digest(), "little"))
    return out


def assinatura_minhash(hashes):
    return tuple(min(((a * h + b) & _MASCARA64) for h in hashes)
                 for a, b in zip(_MH_A, _MH_B))


def jaccard_estimado(sig_a, sig_b):
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)


def simhash(hashes, bits=SIMHASH_BITS):
    contadores = [0] * bits
    for h in hashes:
        for b in range(bits):
            contadores[b] += 1 if (h >> b) & 1 else -1
    sig = 0
    for b in range(bits):
        if contadores[b] > 0:
            sig |= 1 << b
    return sig


def dedup_selecionar(assinaturas, n_selecionar,
                     limiares=DEDUP_LIMIARES):
    """Greedy com LSH: aceita se nenhum vizinho de banda tiver
    Jaccard estimado >= limiar. Passagens com limiar crescente ate
    encher. Devolve (indices, aceites_por_passagem)."""
    por_banda = MINHASH_N // LSH_BANDAS
    selecionados, escolhidos = [], set()
    aceites = []
    for limiar in limiares:
        bandas = {}
        for idx in selecionados:
            sig = assinaturas[idx]
            for b in range(LSH_BANDAS):
                chave = (b, sig[b * por_banda:(b + 1) * por_banda])
                bandas.setdefault(chave, []).append(idx)
        novos = 0
        for idx, sig in enumerate(assinaturas):
            if len(selecionados) >= n_selecionar:
                break
            if idx in escolhidos:
                continue
            vizinhos = set()
            for b in range(LSH_BANDAS):
                chave = (b, sig[b * por_banda:(b + 1) * por_banda])
                vizinhos.update(bandas.get(chave, ()))
            if any(jaccard_estimado(sig, assinaturas[v]) >= limiar
                   for v in vizinhos):
                continue
            selecionados.append(idx)
            escolhidos.add(idx)
            novos += 1
            for b in range(LSH_BANDAS):
                chave = (b, sig[b * por_banda:(b + 1) * por_banda])
                bandas.setdefault(chave, []).append(idx)
        aceites.append(novos)
        if len(selecionados) >= n_selecionar:
            break
    return selecionados, aceites


def diversidade_selecionar(simhashes, n_selecionar,
                          bucket_bits=DIV_BUCKET_BITS):
    """Round-robin entre buckets SimHash (cobertura uniforme)."""
    desloc = SIMHASH_BITS - bucket_bits
    filas = {}
    for idx, sig in enumerate(simhashes):
        filas.setdefault(sig >> desloc, []).append(idx)
    chaves = sorted(filas)
    pos = {k: 0 for k in chaves}
    selecionados = []
    while len(selecionados) < n_selecionar:
        progrediu = False
        for k in chaves:
            if len(selecionados) >= n_selecionar:
                break
            if pos[k] < len(filas[k]):
                selecionados.append(filas[k][pos[k]])
                pos[k] += 1
                progrediu = True
        if not progrediu:
            break
    return selecionados


def entropia(contagens):
    total = sum(contagens)
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total)
                for c in contagens if c > 0)


def preparar_dados(seed, pool, janelas_bytes):
    """Indices por braco de dados + diagnosticos + tempos de prep.
    janelas_bytes: lista de bytes (CTX+1) alinhada com o pool."""
    t0 = time.perf_counter()
    assinaturas, simhashes = [], []
    for janela in janelas_bytes:
        hashes = shingles(canonizar(janela))
        assinaturas.append(assinatura_minhash(hashes))
        simhashes.append(simhash(hashes))
    tempo_features = time.perf_counter() - t0

    rng_rand = random.Random(seed + 621000)
    indices = {"BASE": list(range(SELECIONAR)),
               "RAND50": sorted(rng_rand.sample(range(POOL),
                                                 SELECIONAR))}
    t0 = time.perf_counter()
    indices["DEDUP"], aceites = dedup_selecionar(assinaturas,
                                                 SELECIONAR)
    tempo_dedup = time.perf_counter() - t0
    t0 = time.perf_counter()
    indices["DIV"] = diversidade_selecionar(simhashes, SELECIONAR)
    tempo_div = time.perf_counter() - t0
    assert all(len(v) == SELECIONAR for v in indices.values())

    # mesma permutacao posicional nos 4 bracos (ordem nao confunde)
    perm = list(range(SELECIONAR))
    random.Random(seed + 622000).shuffle(perm)
    batches = {}
    for braco, idxs in indices.items():
        ordenados = [idxs[p] for p in perm]
        batches[braco] = [[pool[i] for i in
                           ordenados[k * BATCH:(k + 1) * BATCH]]
                          for k in range(PASSOS)]

    diagnosticos, prep = {}, {}
    base_set = set(indices["BASE"])
    for braco, idxs in indices.items():
        modulos = Counter(pool[i][0] for i in idxs)
        exatas = Counter((pool[i][0], pool[i][1]) for i in idxs)
        buckets = Counter(simhashes[i] >> (SIMHASH_BITS
                                           - DIV_BUCKET_BITS)
                          for i in idxs)
        diagnosticos[braco] = {
            "modulos_distintos": len(modulos),
            "entropia_modulos_bits": round(
                entropia(list(modulos.values())), 4),
            "janelas_exatas_repetidas": sum(
                c - 1 for c in exatas.values() if c > 1),
            "buckets_simhash": len(buckets),
            "entropia_buckets_bits": round(
                entropia(list(buckets.values())), 4),
            "sobreposicao_base": round(
                len(base_set & set(idxs)) / SELECIONAR, 4)}
    diagnosticos["DEDUP"]["aceites_por_passagem"] = aceites
    prep = {"BASE": 0.0, "RAND50": 0.0,
            "DEDUP": tempo_features / 2 + tempo_dedup,
            "DIV": tempo_features / 2 + tempo_div}
    return batches, diagnosticos, prep


# ------------------------------------------------------------- merge
def selecionar_pares(similaridades, k=MERGE_PARES):
    """Indices dos k pares (de 64) com maior similaridade."""
    ordem = sorted(range(len(similaridades)),
                   key=lambda i: (-similaridades[i], i))
    return sorted(ordem[:k])


def destinos_merge(pares_selecionados, ctx=CTX):
    """Posicoes que vivem nas camadas superiores: par fundido vive
    na posicao impar; posicao par fundida salta o topo."""
    fundidos = set(pares_selecionados)
    return [p for p in range(ctx)
            if not (p % 2 == 0 and p // 2 in fundidos)]


def proibido(qpos, kpos):
    """Mascara causal: query q nao pode ver key k>q."""
    return kpos > qpos


def selecionar_causal(proxys, k=MERGE_PARES):
    """Selecao sequencial causal: decisao do par i usa so proxys<=i
    (proxy_i=cos(h_2i,h_2i-1), bytes<=2i). Orcamento ritmado:
    funde se proxy>0 e merges*2<i+1; forca quando o orcamento
    restante iguala os pares restantes. Exatamente k pares."""
    pares = len(proxys)
    sel, merges = [], 0
    for i, proxy in enumerate(proxys):
        restantes = pares - i
        orcamento = k - merges
        if orcamento <= 0:
            break
        if orcamento == restantes or (proxy > 0
                                      and merges * 2 < i + 1):
            sel.append(i)
            merges += 1
    assert len(sel) == k, (len(sel), k)
    return sel


def ate_alvo(curva, alvo=ALVO_LOSS):
    """curva [(passo, tempo, loss)] -> (passo_interp, tempo_interp)
    ou None se censurado a direita."""
    anterior = None
    for passo, tempo, loss in curva:
        if loss <= alvo:
            if anterior is None:
                return float(passo), float(tempo)
            p0, t0, l0 = anterior
            frac = (l0 - alvo) / max(l0 - loss, 1e-12)
            return p0 + frac * (passo - p0), t0 + frac * (tempo - t0)
        anterior = (passo, tempo, loss)
    return None


def _manifesto(corpus):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "pai": PAI, "seeds": SEEDS, "alfa": ALFA, "lr": LR,
           "passos": PASSOS, "checkpoints": CHECKPOINTS,
           "alvo_loss": ALVO_LOSS, "pool": POOL,
           "selecionar": SELECIONAR, "shingle": SHINGLE,
           "minhash_n": MINHASH_N, "lsh_bandas": LSH_BANDAS,
           "dedup_limiares": DEDUP_LIMIARES,
           "simhash_bits": SIMHASH_BITS,
           "div_bucket_bits": DIV_BUCKET_BITS,
           "merge_camada": MERGE_CAMADA, "merge_pares": MERGE_PARES,
           "topk_frac": TOPK_FRAC,
           "params": {b: params_braco(b) for b in BRACOS}}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def construir(braco, estado, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base

    class FFNEsparsa(nn.Module):
        def __init__(self, mlp, modo):
            super().__init__()
            self.fc1, self.fc2 = mlp[0], mlp[2]
            self.modo = modo
            self.q_soma, self.q_n = 0.0, 0

        def forward(self, x):
            h = self.fc1(x)
            if self.modo == "relu2":
                h = F.relu(h) ** 2
                with torch.no_grad():
                    self.q_soma += float((h > 0).float().mean())
                    self.q_n += 1
            else:  # topk exato por token sobre GELU
                h = F.gelu(h)
                k = int(h.size(-1) * TOPK_FRAC)
                idx = h.topk(k, dim=-1).indices
                mascara = torch.zeros_like(h)
                mascara.scatter_(-1, idx, 1.0)
                h = h * mascara
                with torch.no_grad():
                    self.q_soma += TOPK_FRAC
                    self.q_n += 1
            return self.fc2(h)

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.corpo = base.Transformer(D, CAMADAS, CABECAS, CTX)
            self.corpo.load_state_dict(copy.deepcopy(estado))
            self.braco = braco
            self.seed = seed
            self.merge_contador = 0
            self.sim_selecionada_soma, self.sim_n = 0.0, 0
            if braco.startswith("FFN"):
                modo = "relu2" if braco == "FFN_RELU2" else "topk"
                for bloco in self.corpo.blocos:
                    bloco.mlp = FFNEsparsa(bloco.mlp, modo)

        def _bloco(self, bloco, h, mascara):
            x = bloco.ln1(h)
            x = bloco.atn(x, x, x, attn_mask=mascara,
                          need_weights=False)[0]
            h = h + x
            return h + bloco.mlp(bloco.ln2(h))

        def _fundir(self, h):
            B, T, d = h.shape
            pares = T // 2
            h_par = h[:, 0::2]
            h_impar = h[:, 1::2]
            sim = F.cosine_similarity(h_par, h_impar, dim=-1)
            if self.braco == "MERGE_SIM25":
                sel = sim.topk(MERGE_PARES, dim=-1).indices
            elif self.braco == "MERGE_SIM_CAUSAL":
                # proxy causal: cos(h_par, h_posicao anterior)
                h_ant_todos = torch.cat(
                    [h[:, :1], h[:, :-1]], dim=1)
                proxy = F.cosine_similarity(
                    h_par, h_ant_todos[:, 0::2], dim=-1)
                proxy[:, 0] = -2.0
                sel = torch.tensor(
                    [selecionar_causal(linha)
                     for linha in proxy.detach().tolist()])
            else:
                g = torch.Generator().manual_seed(
                    self.seed * 100000 + self.merge_contador)
                sel = torch.stack([
                    torch.randperm(pares, generator=g)[:MERGE_PARES]
                    for _ in range(B)])
            self.merge_contador += 1
            fundido = torch.zeros(B, pares, dtype=torch.bool)
            fundido.scatter_(1, sel, True)
            with torch.no_grad():
                self.sim_selecionada_soma += float(
                    sim.gather(1, sel).mean())
                self.sim_n += 1
            # destinos: todas as posicoes exceto pares fundidos
            manter = torch.ones(B, T, dtype=torch.bool)
            manter[:, 0::2] = ~fundido
            dest = manter.nonzero()[:, 1].reshape(B, T - MERGE_PARES)
            h_dest = h.gather(
                1, dest.unsqueeze(-1).expand(-1, -1, d))
            eh_fundido = torch.zeros_like(manter)
            eh_fundido[:, 1::2] = fundido
            masc_fundido = eh_fundido.gather(1, dest)
            h_ant = h.gather(
                1, (dest - 1).clamp(min=0).unsqueeze(-1)
                .expand(-1, -1, d))
            h_up = torch.where(masc_fundido.unsqueeze(-1),
                               0.5 * (h_dest + h_ant), h_dest)
            # mascara causal por posicao original do destino
            pos = dest
            q = pos.unsqueeze(2)   # [B,N,1] posicao da query
            kpos = pos.unsqueeze(1)  # [B,1,N] posicao da key
            mascara = torch.zeros(B, pos.size(1), pos.size(1))
            mascara = mascara.masked_fill(kpos > q,
                                          float("-inf"))
            mascara = mascara.repeat_interleave(CABECAS, dim=0)
            return h_up, dest, mascara

        def forward(self, x):
            T = x.size(1)
            mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
            h = self.corpo.emb(x) + self.corpo.pos(torch.arange(T))
            if self.braco.startswith("MERGE"):
                for bloco in self.corpo.blocos[:MERGE_CAMADA]:
                    h = self._bloco(bloco, h, mascara)
                h_up, dest, mascara_up = self._fundir(h)
                for bloco in self.corpo.blocos[MERGE_CAMADA:]:
                    h_up = self._bloco(bloco, h_up, mascara_up)
                h = h.scatter(1, dest.unsqueeze(-1)
                              .expand(-1, -1, h.size(-1)), h_up)
            else:
                for bloco in self.corpo.blocos:
                    h = self._bloco(bloco, h, mascara)
            return self.corpo.saida(self.corpo.ln_f(h))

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
                modelo(x).reshape(-1, VOCAB), y.reshape(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def treinar(braco, seed, val, modulos, estado, batches,
            diagnostico=None, tempo_prep=0.0):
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
    curva = []
    tempo_treino, tempo_eval = 0.0, 0.0
    for passo, lote in enumerate(batches, 1):
        t0 = time.perf_counter()
        xs = [modulos["treino"][m][j:j + CTX + 1] for m, j in lote]
        dados = torch.stack(xs)
        x, y = dados[:, :CTX], dados[:, 1:CTX + 1]
        loss = F.cross_entropy(modelo(x).reshape(-1, VOCAB),
                               y.reshape(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        tempo_treino += time.perf_counter() - t0
        if passo in CHECKPOINTS:
            te = time.perf_counter()
            curva.append((passo, round(tempo_treino + tempo_prep, 2),
                          round(_avaliar(modelo, val), 4)))
            tempo_eval += time.perf_counter() - te
    alvo = ate_alvo(curva)
    res = {"condicao": braco, "seed": seed, "pai": PAI.get(braco),
           "params": params_braco(braco),
           "loss_validacao_final": curva[-1][2],
           "curva": [{"passo": p, "tempo_s": t, "loss_val": l}
                     for p, t, l in curva],
           "tempo_treino_s": round(tempo_treino, 2),
           "tempo_prep_s": round(tempo_prep, 2),
           "tempo_total_s": round(tempo_treino + tempo_prep, 2),
           "tempo_eval_s": round(tempo_eval, 2),
           "tokens_total": PASSOS * TOKENS_POR_PASSO,
           "alcancou_alvo": alvo is not None,
           "passo_alvo": round(alvo[0], 2) if alvo else None,
           "tempo_alvo_s": round(alvo[1], 2) if alvo else None,
           "tokens_alvo": (round(alvo[0] * TOKENS_POR_PASSO)
                           if alvo else None)}
    diag = dict(diagnostico or {})
    if braco.startswith("MERGE"):
        diag["tokens_camada_superior"] = CTX - MERGE_PARES
        diag["similaridade_pares_fundidos"] = round(
            modelo.sim_selecionada_soma / max(modelo.sim_n, 1), 4)
    if braco.startswith("FFN"):
        qs = [b.mlp.q_soma / max(b.mlp.q_n, 1)
              for b in modelo.corpo.blocos]
        diag["q_ativo_medio"] = round(sum(qs) / len(qs), 4)
        diag["q_ativo_por_camada"] = [round(q, 4) for q in qs]
    res["diagnosticos"] = diag
    return res


def preflight():
    import torch
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    man = _manifesto(corpus)
    # smoke de integracao: constroi e faz forward de cada braco
    torch.manual_seed(6700)
    estado = copy.deepcopy(
        base.Transformer(D, CAMADAS, CABECAS, CTX).state_dict())
    x = torch.randint(0, VOCAB, (2, CTX))
    for braco in BRACOS:
        modelo = construir(braco, estado, 6700)
        with torch.no_grad():
            saida = modelo(x)
        assert saida.shape == (2, CTX, VOCAB), (braco, saida.shape)
    # sonda causal: perturbar bytes > corte nao muda logits <= corte
    for braco in BRACOS:
        modelo = construir(braco, estado, 6700)
        modelo.eval()
        for corte in (32, 64):
            x2 = x.clone()
            g = torch.Generator().manual_seed(corte)
            x2[:, corte + 1:] = torch.randint(
                0, VOCAB, x2[:, corte + 1:].shape, generator=g)
            with torch.no_grad():
                modelo.merge_contador = 0
                l1 = modelo(x)[:, :corte + 1]
                modelo.merge_contador = 0
                l2 = modelo(x2)[:, :corte + 1]
                d = (l1 - l2).abs().max().item()
            print(f"SONDA {braco} corte={corte} maxdiff={d:.2e}",
                  flush=True)
            if braco != "MERGE_SIM25":
                assert d < 1e-5, (braco, corte, d)
    # smoke de selecao em assinaturas sinteticas com duplicados
    sigs = [assinatura_minhash(shingles(canonizar(
        b"def %s(x):\n    return x + 1\n"
        % (bytes([97 + (i % 50) % 26])
           + bytes([97 + ((i % 50) // 26)])))))
        for i in range(200)]
    sel, _ = dedup_selecionar(sigs, 50)
    assert len(sel) == 50 and len(set(sel)) == 50
    Path("merge-causal-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} params={man['params']}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="merge-causal-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "6700"))
    assert seed in SEEDS, f"seed {seed} fora de 6700-6711"
    _, val, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    assert man == _manifesto(corpus), "manifesto diverge"
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    estado = copy.deepcopy(m0.state_dict())
    pool = gerar_pool(seed, modulos["treino"])
    janelas = [bytes(modulos["treino"][m][j:j + CTX + 1].tolist())
               for m, j in pool]
    batches_dados, diagnosticos, prep = preparar_dados(
        seed, pool, janelas)
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        batches = batches_dados.get(braco, batches_dados["BASE"])
        try:
            res.append(treinar(
                braco, seed, val, modulos, estado, batches,
                diagnosticos.get(braco), prep.get(braco, 0.0)))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
        Path("merge-causal.json").write_text(json.dumps(
            {"experimento": "MERGE-CAUSAL-CONFIRMACAO",
             "seed": seed, "ordem": ordem,
             "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"], "resultados": res},
            indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("merge-causal.json").write_text(json.dumps(
        {"experimento": "MERGE-CAUSAL-CONFIRMACAO", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"tempo={r['tempo_total_s']}"), flush=True)


if __name__ == "__main__":
    main()
