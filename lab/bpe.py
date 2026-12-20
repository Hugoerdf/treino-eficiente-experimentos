"""BPE camada 1 (preparado 2026-12-20, nao lancado).

Pergunta: tokenizar com BPE (treinado SO no split de treino do corpus
CPython congelado) melhora loss por BYTE e tempo ate loss alvo, contra
byte-level vocab256, com o mesmo corpo de modelo e os mesmos bytes
vistos? Sequencia acordada: BPE primeiro, curriculo segundo, MTP terceiro.

Desenho justo (FREEZE.md):
- Primario iso-bytes: ctx_tokens = round(128 / bytes_por_token_treino)
  por vocab, batch 8, 600 passos => ~mesmos bytes/contexto e dados.
- Secundario iso-tokens: bpe4096 ctx128 (ve ~3-4x bytes; pratico,
  nao e a comparacao primaria).
- Metrica primaria: loss de validacao por BYTE (nats/byte), soma CE /
  bytes-alvo. Loss/token entre vocabs nao e comparavel.
- Corpo identico 21,4M (d384, 12 camadas); embedding amarrada cresce
  com vocab: extra declarado, compensacao parametrica e fase 2.
- FP32, alfa 0,1, AdamW lr 1e-3 constante: uma variavel de cada vez.
- Tokenizador: merges so do treino, pretoken regex congelada, hash
  selado em preflight; validacao/teste nunca treinam merges.
"""
import hashlib, heapq, json, math, os, re, time
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN = re.compile(rb" ?[A-Za-z_][A-Za-z0-9_]*| ?[0-9]+|\s+|[^\sA-Za-z0-9_]+")
VOCABS = [1024, 2048, 4096, 8192]
ALFA, LR, PASSOS, BATCH = 0.1, 1e-3, 600, 8
SEEDS = list(range(400, 412))
# FREEZE: contexto iso-bytes = 128 bytes (byte256 ctx128). Qualquer
# ctx derivado de outra base (ex. 512 -> ctx299 p/ bpt 1,7138) e bug,
# nao desenho: o preflight aborta se divergir da simulacao selada.
CTX_BYTES = 128
BPT_SIMULACAO = {1024: 2.5589, 2048: 2.9927, 4096: 3.3665, 8192: 3.6919}


# ---------------------------------------------------------- tokenizador
def treinar_merges(dados_treino, vocab_max):
    """BPE byte-level incremental dentro de chunks pretokenizados."""
    palavras = {tuple(c): n for c, n in Counter(PRETOKEN.findall(dados_treino)).items()}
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
                par = p; break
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
                    # Re-inserir com a contagem nova: sem isto, um par cuja
                    # contagem diminuiu fica so com entradas stale no heap
                    # e pode nunca ser reconsiderado (merges a menos /
                    # compressao pior, dependente da ordem dos dados).
                    heapq.heappush(heap, (-pares[(a, b)], (a, b)))
                onde[(a, b)].discard(w)
            nova, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == par:
                    nova.append(novo); i += 2
                else:
                    nova.append(w[i]); i += 1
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
                    nova.append(novo); i += 2
                else:
                    nova.append(ids[i]); i += 1
            ids = nova
        self.cache[chunk] = ids
        return ids

    def codificar(self, dados):
        out = []
        for chunk in PRETOKEN.findall(dados):
            out.extend(self.chunk(chunk))
        return out


def ctx_iso_bytes(bytes_por_token):
    return max(8, round(CTX_BYTES / bytes_por_token))


def modulos_elegiveis(toks_split, ctx):
    """Modulos onde cabe uma janela (x=ctx, y=ctx deslocado 1).

    A amostragem sorteia inicio em [0, len-ctx-1): exige len > ctx+1
    TOKENS. Filtrar por bytes (>200) nao basta: um modulo curto
    tokenizado pode ter menos tokens que ctx+1 (run 50664678994,
    seed407: len-ctx-1=-45 -> randint com limite negativo).
    Excluir e renormalizar os pesos alfa sobre os elegiveis e
    equivalente a re-sortear ate sair um elegivel.
    """
    return {m: d for m, d in toks_split.items() if len(d) > ctx + 1}


def loss_por_byte(soma_ce_nats, bytes_alvo):
    assert bytes_alvo > 0
    return soma_ce_nats / bytes_alvo


# ---------------------------------------------------------------- gates
def _t_quantil_95(gl):
    # valores tabelados suficientes p/ N de seeds planeado
    tabela = {7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796,
              15: 1.753, 20: 1.725, 23: 1.714, 30: 1.697}
    if gl in tabela:
        return tabela[gl]
    return 1.645 if gl > 30 else tabela[min(tabela, key=lambda k: abs(k - gl))]


def ic_unilateral95(valores):
    n = len(valores)
    media = sum(valores) / n
    if n < 2:
        return media, None, None, None
    sd = math.sqrt(sum((x - media) ** 2 for x in valores) / (n - 1))
    margem = _t_quantil_95(n - 1) * sd / math.sqrt(n)
    return media, media - margem, media + margem, sd


def gate_bpe(d_loss_byte, razoes_tempo_alvo):
    """d = loss/byte BPE - byte (negativo melhor). Avanca se sup95<-0,005
    e tempo-ate-alvo geometrico <=0,9x byte. Ver FREEZE."""
    media, inf, sup, sd = ic_unilateral95(d_loss_byte)
    geo = math.exp(sum(math.log(r) for r in razoes_tempo_alvo) / len(razoes_tempo_alvo)) \
        if razoes_tempo_alvo else None
    veredito = "avanca" if (sup is not None and sup < -0.005
                            and geo is not None and geo <= 0.9) else \
        "rejeita" if (inf is not None and inf > 0) else "inconclusivo"
    return {"d_medio": media, "inf95": inf, "sup95": sup, "sd": sd,
            "razao_tempo_alvo_geo": geo, "veredito": veredito}


# ---------------------------------------------------------------- treino
def _preflight():
    import exp0003 as base
    treino, val, corpus, modulos = base.carregar_corpus()
    dados_treino = bytes(treino.tolist())
    merges = treinar_merges(dados_treino, max(VOCABS))
    # Fail-closed: corpus tem hash selado e a simulacao mediu a
    # compressao no mesmo corpus. Merges a menos ou bpt longe da
    # simulacao = bug de treino/dados, abortar antes da matriz
    # (run 50664678994: bpt1024=1,7138 vs 2,5589 simulado).
    assert len(merges) == max(VOCABS) - 256, \
        f"merges incompletos: {len(merges)} != {max(VOCABS) - 256}"
    info = {}
    bpt_ant = 0.0
    for v in VOCABS:
        cod = Codificador(merges, v)
        tok = cod.codificar(dados_treino)
        bpt = len(dados_treino) / len(tok)
        assert bpt > bpt_ant, f"bpt nao monotono em vocab {v}: {bpt}"
        bpt_ant = bpt
        esperado = BPT_SIMULACAO[v]
        # Tolerancia 2%: a correcao do heap (re-inserir pares que
        # diminuiram) melhora merges vs simulacao ~0,2-1% em corpus
        # local; divergencia tipo 1,7138 vs 2,5589 (-33%) continua a abortar.
        assert abs(bpt - esperado) / esperado < 0.02, \
            f"bpt vocab {v} divergiu da simulacao: {bpt:.4f} vs {esperado}"
        info[str(v)] = {"bytes_por_token_treino": bpt,
                        "ctx_iso_bytes": ctx_iso_bytes(bpt),
                        "tokens_treino": len(tok)}
    manifesto = {"merges": merges, "vocabs": info,
                 "corpus_hash": corpus["hash_global"],
                 "pretoken": PRETOKEN.pattern.decode()}
    manifesto["hash"] = hashlib.sha256(
        json.dumps(manifesto, sort_keys=True).encode()).hexdigest()
    Path("bpe-manifesto.json").write_text(json.dumps(manifesto))
    print(json.dumps({k: manifesto[k] for k in ("vocabs", "hash")}, indent=2))


def main():
    import copy
    import torch
    import torch.nn.functional as F
    import exp0003 as base

    if "--preflight" in os.sys.argv:
        _preflight(); return
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "400"))
    assert seed in SEEDS
    manifesto = json.loads(Path("bpe-manifesto.json").read_text())
    merges = [tuple(p) for p in manifesto["merges"]]
    _, _, corpus, modulos = base.carregar_corpus()
    assert corpus["hash_global"] == manifesto["corpus_hash"]

    # tokeniza modulos por vocab (bytes originais recuperados dos tensores)
    bytes_mod = {c: {m: bytes(t.tolist()) for m, t in d.items()}
                 for c, d in modulos.items()}
    condicoes = [("byte256", 256, CTX_BYTES)]
    for v in VOCABS:
        condicoes.append((f"bpe{v}", v, manifesto["vocabs"][str(v)]["ctx_iso_bytes"]))
    condicoes.append(("bpe4096-ctx128", 4096, CTX_BYTES))  # secundario iso-tokens

    torch.manual_seed(seed)
    m0 = base.Transformer(384, 12, 6, 128, vocab=256)
    estado_corpo = {k: v.clone() for k, v in m0.state_dict().items()
                    if not k.startswith(("emb.", "saida."))}
    emb0 = m0.emb.weight.detach().clone()

    resultados = []
    rot = seed % len(condicoes)
    for nome, vocab, ctx in condicoes[rot:] + condicoes[:rot]:
        cod = Codificador(merges, vocab) if vocab > 256 else None
        tam = tamanhos_tokens(merges, vocab)
        toks_todos = {c: {m: (cod.codificar(b) if cod else list(b))
                          for m, b in d.items() if len(b) > 200}
                      for c, d in bytes_mod.items()}
        # Elegibilidade em TOKENS para este ctx (ver modulos_elegiveis):
        # modulo curto demais para a janela sai da amostragem e da
        # avaliacao, em vez de rebentar no randint.
        toks = {c: modulos_elegiveis(d, ctx) for c, d in toks_todos.items()}
        excluidos = {c: len(toks_todos[c]) - len(toks[c]) for c in toks}
        assert toks["treino"] and toks["validacao"], \
            f"{nome}: sem modulos elegiveis p/ ctx={ctx} excluidos={excluidos}"
        modelo = base.Transformer(384, 12, 6, ctx, vocab=vocab)
        with torch.no_grad():
            for k, v in modelo.state_dict().items():
                if k in estado_corpo and v.shape == estado_corpo[k].shape:
                    v.copy_(estado_corpo[k])
            g = torch.Generator().manual_seed(seed + 777)
            modelo.emb.weight.normal_(0, 0.02, generator=g)
            modelo.emb.weight[:256].copy_(emb0)
        params = list(modelo.parameters())
        opt = torch.optim.AdamW(
            [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
             {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
            lr=LR, betas=(0.9, 0.95))
        nomes = sorted(toks["treino"])
        pesos = torch.tensor([len(bytes_mod["treino"][m]) ** ALFA for m in nomes],
                             dtype=torch.double)
        probs = pesos / pesos.sum()
        ger = torch.Generator().manual_seed(seed + 100000)
        curva, t0 = [], time.perf_counter()
        for passo in range(1, PASSOS + 1):
            esc = torch.multinomial(probs, BATCH, replacement=True, generator=ger)
            xs, ys = [], []
            for i in esc.tolist():
                dados = toks["treino"][nomes[i]]
                j = int(torch.randint(len(dados) - ctx - 1, (1,), generator=ger))
                xs.append(dados[j:j + ctx]); ys.append(dados[j + 1:j + ctx + 1])
            x, y = torch.tensor(xs), torch.tensor(ys)
            loss = F.cross_entropy(modelo(x).view(-1, vocab), y.view(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            if passo % 100 == 0:
                curva.append({"passo": passo,
                              "tempo_s": round(time.perf_counter() - t0, 2),
                              "loss_byte_val": round(_avaliar(
                                  modelo, toks["validacao"], ctx, vocab, tam), 5)})
        dt = time.perf_counter() - t0
        r = {"condicao": nome, "vocab": vocab, "ctx": ctx, "seed": seed,
             "modulos_excluidos_curto": excluidos,
             "params": sum(p.numel() for p in params),
             "loss_byte_final": curva[-1]["loss_byte_val"],
             "tempo_s": round(dt, 2), "curva": curva}
        resultados.append(r)
        print(f"COND {nome} seed={seed} loss_byte={r['loss_byte_final']} "
              f"tempo={r['tempo_s']}", flush=True)
    Path("bpe.json").write_text(json.dumps(
        {"experimento": "BPE-CAMADA1", "seed": seed,
         "manifesto_hash": manifesto["hash"], "resultados": resultados}, indent=2))


def _avaliar(modelo, toks_val, ctx, vocab, tam):
    """Loss/byte deterministica: janelas nao sobrepostas por modulo."""
    import torch
    import torch.nn.functional as F
    modelo.eval()
    soma, bytes_alvo = 0.0, 0
    with torch.no_grad():
        for m in sorted(toks_val):
            dados = toks_val[m]
            if len(dados) <= ctx + 1:
                continue  # curto demais p/ uma janela; nao contribui
            for ini in range(0, len(dados) - ctx - 1, ctx):
                x = torch.tensor([dados[ini:ini + ctx]])
                y = dados[ini + 1:ini + ctx + 1]
                logits = modelo(x).view(-1, vocab)
                soma += F.cross_entropy(logits, torch.tensor(y),
                                        reduction="sum").item()
                bytes_alvo += sum(tam[t] for t in y)
    modelo.train()
    return loss_por_byte(soma, bytes_alvo)


if __name__ == "__main__":
    main()
