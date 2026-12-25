"""Execucao/geometria CPU — screening (preparado 2026-12-25, NAO lancado).

Pergunta: sem mudar precisao (FP32 em todos os bracos), modelo nem
dados, quanto tempo-ate-qualidade se ganha so com GEOMETRIA de batch
e EXECUCAO? Todas as lanes CPU anteriores fixaram batch 8 x ctx128,
2 threads, eager — essa combinacao nunca foi variada.

Bracos (6, mesmo job/runner, seeds novas 5200-5211, ordem rodada,
init emparelhada, corpus CPython congelado via lab/exp0003.py,
alfa 0,1, AdamW betas (0,9;0,95) wd 0,1/0,0 como historico):
  BASE      batch 8,  600 passos, lr 1e-3,        2 threads, eager
  B4        batch 4, 1200 passos, lr 1e-3/sqrt(2), 2 threads, eager
  B16       batch 16, 300 passos, lr 1e-3*sqrt(2), 2 threads, eager
  B32       batch 32, 150 passos, lr 2e-3,          2 threads, eager
  THREADS4  batch 8,  600 passos, lr 1e-3,         4 threads, eager
  COMPILE   batch 8,  600 passos, lr 1e-3,         2 threads,
            torch.compile CPU (inductor, mode default)

Iso-tokens estrito: lista-mestra de 4800 sequencias por seed,
pre-gerada e PARTILHADA; cada braco consome a mesma lista na mesma
ordem, so agrupada em lotes do seu tamanho. Total identico:
4800 seq x 128 = 614.400 tokens/braco. LR escala sqrt(batch/8)
(regra declarada, nao afinada por braco — afinar LR por braco
contaminaria a geometria com tuning).

Hipotese: em CPU com batch pequeno, overhead por passo (Python,
optimizer, clip) e GEMMs com M pequeno pesam; batch maior compra
tokens/s mas paga com menos updates — existe um otimo de
tempo-ate-qualidade fora do batch 8 historico. THREADS4 testa se
fixar 2 threads num runner de 4 vCPU desperdica metade da maquina.
COMPILE testa fusao inductor em CPU (so usado antes em Kaggle GPU);
o tempo de compilacao e COBRADO no tempo-ate-alvo (curva de tempo
inclui compile_s), sem fallback silencioso: erro de compilacao fica
registado como erro do braco, nao vira eager disfarcado.

Nao repete mortos: precisao intocada (BF16 autocast/ativacoes e
INT8 ficam fora), nenhum kernel proprio (FORJA fora), tokenizacao
intocada (BPE limpo fora), arquitetura intocada (Sprint50/30x e
SCALE-PROBE fora). Se geometria/threads/compile ganharem, empilham
depois sobre a receita promovida — nao competem com ela aqui.

Metrica: checkpoints por TOKENS consumidos (10/20/30/50/80/100% do
orcamento), avaliacao comum ctx128 fora do relogio. Alvo loss_val
<= 2,55 (acima do denso historico 2,4749 a 600 passos alfa 0,1:
alcancavel antes do fim, nao trivial no inicio). Tempo/tokens-ate-
alvo por interpolacao linear; censurado entra penalizado no
analisador, nunca como vitoria silenciosa.

Gates (analisar_execucao_precisao.py): avanca se mediana da razao
de tempo-ate-alvo vs BASE <= 0,90, >=8/12 vitorias, mediana da
razao de tokens-ate-alvo <= 1,10 (nao comprar tempo com >10%
tokens extra) e loss final media nao pior que BASE +0,005.
Forte: razao tempo <= 0,75. Da familia batch so avanca o melhor;
THREADS4/COMPILE sao independentes e podem avancar ambos.
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

D, CAMADAS, CABECAS, CTX, VOCAB = 384, 12, 6, 128, 256
SEEDS = list(range(5200, 5212))
ALFA, LR_BASE = 0.1, 1e-3
SEQ_TOTAL = 4800                      # sequencias por braco (iso-tokens)
TOKENS_TOTAL = SEQ_TOTAL * CTX        # 614.400
CHECKPOINTS_SEQ = [480, 960, 1440, 2400, 3840, 4800]
ALVO_LOSS = 2.55
PARAMS = 21_441_792

# braco -> (batch, threads, compile)
CONFIG = {
    "BASE":     {"batch": 8,  "threads": 2, "compile": False},
    "B4":       {"batch": 4,  "threads": 2, "compile": False},
    "B16":      {"batch": 16, "threads": 2, "compile": False},
    "B32":      {"batch": 32, "threads": 2, "compile": False},
    "THREADS4": {"batch": 8,  "threads": 4, "compile": False},
    "COMPILE":  {"batch": 8,  "threads": 2, "compile": True},
}
BRACOS = list(CONFIG)
ELEGIVEIS = [b for b in BRACOS if b != "BASE"]
FAMILIA_BATCH = ["B4", "B16", "B32"]


def lr_braco(braco):
    return LR_BASE * math.sqrt(CONFIG[braco]["batch"] / 8)


def passos_braco(braco):
    assert SEQ_TOTAL % CONFIG[braco]["batch"] == 0
    return SEQ_TOTAL // CONFIG[braco]["batch"]


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def gerar_sequencias(seed, modulos_treino):
    """Lista-mestra (modulo, offset) alfa 0,1, partilhada entre
    bracos: mesma lista, mesma ordem, so o agrupamento muda."""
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
    seqs = []
    for _ in range(SEQ_TOTAL):
        u = rng.random()
        i = next(k for k, c in enumerate(cum) if u <= c)
        j = rng.randrange(tamanhos[i] - CTX - 1)
        seqs.append((nomes[i], j))
    return seqs


def agrupar(seqs, batch):
    """Agrupa a lista-mestra em lotes consecutivos de `batch`."""
    assert len(seqs) % batch == 0
    return [seqs[i:i + batch] for i in range(0, len(seqs), batch)]


def ate_alvo(curva, alvo=ALVO_LOSS):
    """curva: [(tokens, tempo_s, loss_val)] ordenada por tokens.
    Tempo inclui compile_s quando aplicavel. Interpolacao linear."""
    anterior = None
    for tokens, tempo, loss in curva:
        if loss <= alvo:
            if anterior is None:
                frac, tok0, t0 = 1.0, 0, 0.0
            else:
                tok0, t0, l0 = anterior
                frac = (l0 - alvo) / (l0 - loss) if l0 > loss else 1.0
            return {"alcancou": True,
                    "tokens_ate_alvo": round(tok0 + frac * (tokens - tok0)),
                    "tempo_ate_alvo_s": round(t0 + frac * (tempo - t0), 2)}
        anterior = (tokens, tempo, loss)
    return {"alcancou": False, "tokens_ate_alvo": None,
            "tempo_ate_alvo_s": None}


def _manifesto(corpus):
    man = {"corpus_hash": corpus["hash_global"], "bracos": BRACOS,
           "config": CONFIG, "seeds": SEEDS, "alfa": ALFA,
           "lr": {b: lr_braco(b) for b in BRACOS},
           "seq_total": SEQ_TOTAL, "tokens_total": TOKENS_TOTAL,
           "checkpoints_seq": CHECKPOINTS_SEQ, "alvo_loss": ALVO_LOSS,
           "params": PARAMS, "precisao": "fp32_todos"}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def preflight():
    import exp0003 as base
    _, _, corpus, _ = base.carregar_corpus()
    man = _manifesto(corpus)
    Path("execucao-precisao-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT hash={man['hash'][:16]} bracos={BRACOS} "
          f"tokens/braco={TOKENS_TOTAL}", flush=True)


def _avaliar(modelo, val, lotes=16):
    """Avaliacao comum a todos os bracos: batch 8, ctx128, janelas
    fixas seed 1234, modelo eager, fora do relogio de treino."""
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    modelo.eval()
    gerador = torch.Generator().manual_seed(1234)
    perdas = []
    with torch.no_grad():
        for _ in range(lotes):
            x, y = base.lote(val, 8, CTX, gerador)
            perdas.append(F.cross_entropy(
                modelo(x).view(-1, VOCAB), y.view(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def treinar(braco, seed, val, modulos, estado, seqs):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    cfg = CONFIG[braco]
    if cfg["threads"] > (os.cpu_count() or 1):
        raise RuntimeError(
            f"{braco} pede {cfg['threads']} threads, "
            f"cpu_count={os.cpu_count()}")
    torch.set_num_threads(cfg["threads"])
    try:
        modelo = base.Transformer(D, CAMADAS, CABECAS, CTX)
        modelo.load_state_dict(copy.deepcopy(estado))
        assert sum(p.numel() for p in modelo.parameters()) == PARAMS
        params = list(modelo.parameters())
        opt = torch.optim.AdamW(
            [{"params": [p for p in params if p.dim() >= 2],
              "weight_decay": 0.1},
             {"params": [p for p in params if p.dim() < 2],
              "weight_decay": 0.0}],
            lr=lr_braco(braco), betas=(0.9, 0.95))
        lotes = agrupar(seqs, cfg["batch"])

        def montar(lote):
            xs, ys = [], []
            for m, j in lote:
                dados = modulos["treino"][m]
                xs.append(dados[j:j + CTX])
                ys.append(dados[j + 1:j + CTX + 1])
            return torch.stack(xs), torch.stack(ys)

        compile_s = 0.0
        frente = modelo
        if cfg["compile"]:
            # Compila com fwd+bwd num lote real, sem step: o custo
            # fica registado e cobrado no tempo-ate-alvo. Sem fallback:
            # falha de compilacao = erro do braco.
            frente = torch.compile(modelo)
            x0, y0 = montar(lotes[0])
            t0 = time.perf_counter()
            loss0 = F.cross_entropy(
                frente(x0).view(-1, VOCAB), y0.view(-1))
            loss0.backward()
            compile_s = time.perf_counter() - t0
            opt.zero_grad(set_to_none=True)
            assert math.isfinite(loss0.item()), "loss compile nao finita"

        curva, tempo_treino, tempo_eval = [], 0.0, 0.0
        seq_feitas = 0
        for lote in lotes:
            t0 = time.perf_counter()
            x, y = montar(lote)
            loss = F.cross_entropy(
                frente(x).view(-1, VOCAB), y.view(-1))
            assert math.isfinite(loss.item()), f"loss nao finita {braco}"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tempo_treino += time.perf_counter() - t0
            seq_feitas += cfg["batch"]
            if seq_feitas in CHECKPOINTS_SEQ:
                te = time.perf_counter()
                loss_val = _avaliar(modelo, val)
                tempo_eval += time.perf_counter() - te
                curva.append((seq_feitas * CTX,
                              round(compile_s + tempo_treino, 2),
                              round(loss_val, 4)))
        assert seq_feitas == SEQ_TOTAL and len(curva) == len(
            CHECKPOINTS_SEQ)
        alvo = ate_alvo(curva)
        return {"condicao": braco, "seed": seed,
                "elegivel": braco in ELEGIVEIS, "params": PARAMS,
                "batch": cfg["batch"], "passos": passos_braco(braco),
                "lr": lr_braco(braco), "threads": cfg["threads"],
                "cpu_count": os.cpu_count(),
                "loss_validacao_final": curva[-1][2],
                "curva": [{"tokens": t, "tempo_s": s, "loss_val": l}
                          for t, s, l in curva],
                "tempo_treino_s": round(tempo_treino, 2),
                "compile_s": round(compile_s, 2),
                "tempo_total_s": round(compile_s + tempo_treino, 2),
                "tempo_eval_s": round(tempo_eval, 2),
                "tokens_total": TOKENS_TOTAL,
                "tokens_s_steady": round(
                    TOKENS_TOTAL / tempo_treino, 1),
                **alvo}
    finally:
        torch.set_num_threads(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto",
                    default="execucao-precisao-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "5200"))
    assert seed in SEEDS, f"seed {seed} fora de 5200-5211"
    _, val, corpus, modulos = base.carregar_corpus()
    man = json.loads(Path(args.manifesto).read_text())
    assert man == _manifesto(corpus), "manifesto diverge"
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    seqs = gerar_sequencias(seed, modulos["treino"])
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, val, modulos, estado, seqs))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "elegivel": braco in ELEGIVEIS,
                        "erro": f"{type(e).__name__}: {e}"})
        Path("execucao_precisao.json").write_text(json.dumps(
            {"experimento": "EXECUCAO-PRECISAO-GEOMETRIA",
             "seed": seed, "ordem": ordem,
             "corpus_hash": corpus["hash_global"],
             "manifesto_hash": man["hash"], "resultados": res},
            indent=1))
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("execucao_precisao.json").write_text(json.dumps(
        {"experimento": "EXECUCAO-PRECISAO-GEOMETRIA",
         "seed": seed, "ordem": ordem,
         "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"tempo_total={r['tempo_total_s']} "
                 f"compile={r['compile_s']} "
                 f"alvo_t={r['tempo_ate_alvo_s']} "
                 f"alvo_tok={r['tokens_ate_alvo']}"), flush=True)


if __name__ == "__main__":
    main()
