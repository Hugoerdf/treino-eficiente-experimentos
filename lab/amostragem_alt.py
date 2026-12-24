"""Alternativas de amostragem CPU — screening (preparado 2026-12-24,
NAO lancado).

Origem: desenho congelado 2026-12-20 (alternativas-alfa/SCREENING.md),
nunca lancado. Ajuste registado: sai o braco F1-divida (confirmacao
234 seeds empatou com exposicao media; B-alfa inconclusivo 9/12) —
regua passa a ser so o controlo alfa -0,5. Restam as 4 politicas
nunca testadas em treino real.

Bracos (5, mesmo job/runner, seeds novas 4500-4511, ordem rodada,
600 passos, batch 8, ctx 128, modelo 21,4M, AdamW lr1e-3,
corpus CPython congelado via lab/exp0003.py):
  ALFA-0.5     controlo: P(m) prop. tamanho^-0,5
  DIFICULDADE  estatico custo zero: P(m) prop. (score-min+0,1)^2,
               score = formula dificuldade congelada do curriculo
               (entropia/unicos/zlib, z medio)
  ESTRATIFICADA sem reposicao no passo: 2 amostras por quartil de
               tamanho, dentro do quartil maior défice face a alvo
               uniforme por modulo; 8 modulos distintos/passo
  UCB          bandit: score = 10*EMA(queda loss modulo)
               + 0,5*sqrt(2 ln(passo+1)/(exposicoes+1)),
               softmax temperatura 0,5, sem sondagem extra
  GRADIENTE    score = 10*EMA(queda loss modulo)
               - 0,5*exposicao_relativa_cluster,
               softmax temperatura 0,5; cluster = quartil tamanho x
               tercil dificuldade (12 clusters, preflight);
               penaliza repetir cluster parecido, sem sondagem extra

Bracos probabilisticos: mistura uniforme 2,86% (piso, como B-alfa)
para nenhum modulo morrer. EMA: queda = ema_loss_anterior - loss
amostra; ema_loss/ema_queda com alpha 0,1, loss por amostra
(reduction none, media no ctx) dos batches ja treinados.
RNG amostragem Random(seed+600000) igual nos bracos (mesma fonte de
aleatoriedade; politicas divergem pelo uso), init torch.manual_seed.
Manifesto preflight sela nomes/tamanhos/scores/quartis/clusters/hash;
matriz recalcula e aborta em mismatch. Erro num braco nao apaga os
outros.

Gates screening (analisar_amostragem_alt.py): avanca max 2 com
diff medio <=-0,01 vs ALFA-0.5, >=8/12 vitorias, tempo <=1,05x
controlo (razao media pareada). Melhor diff >-0,005 rejeita a
familia. Screening seleciona, nao confirma.
"""
import argparse, copy, hashlib, json, math, os, random, time, zlib
from collections import Counter
from pathlib import Path

PASSOS, BATCH, CTX = 600, 8, 128
SEEDS = list(range(4500, 4512))
BRACOS = ["ALFA-0.5", "DIFICULDADE", "ESTRATIFICADA", "UCB", "GRADIENTE"]
ELEGIVEIS = {"DIFICULDADE", "ESTRATIFICADA", "UCB", "GRADIENTE"}
PISO = 0.0286
FORMULA_DIFICULDADE = (
    "score(m)=mean_k z_k(m); k em {entropia_bytes/8, "
    "fracao_bytes_unicos/256, len(zlib.compress(dados,6))/len(dados)}; "
    "z entre modulos de treino (media e sd populacional)")


def componentes_dificuldade(dados: bytes):
    n = len(dados)
    cont = Counter(dados)
    entropia = -sum((c / n) * math.log2(c / n) for c in cont.values()) / 8
    return entropia, len(cont) / 256, len(zlib.compress(dados, 6)) / n


def scores_dificuldade(modulos_bytes):
    nomes = sorted(modulos_bytes)
    comps = {m: componentes_dificuldade(modulos_bytes[m]) for m in nomes}
    scores = {m: 0.0 for m in nomes}
    for k in range(3):
        vals = [comps[m][k] for m in nomes]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        for m in nomes:
            scores[m] += (comps[m][k] - mu) / sd / 3
    return scores


def grupos(ordenados, n_grupos):
    n = len(ordenados)
    return {m: min(n_grupos - 1, (n_grupos * i) // n)
            for i, m in enumerate(ordenados)}


def _softmax(logits, temperatura=1.0):
    mx = max(logits)
    w = [math.exp((x - mx) / temperatura) for x in logits]
    s = sum(w)
    return [x / s for x in w]


def _com_piso(probs):
    m = len(probs)
    return [(1 - PISO) * p + PISO / m for p in probs]


class Politica:
    """Amostrador por braco; estado adaptativo partilhado UCB/GRADIENTE."""

    def __init__(self, braco, nomes, tamanhos, scores, quartil, cluster):
        self.braco, self.nomes = braco, nomes
        self.tamanhos = [tamanhos[m] for m in nomes]
        self.scores = [scores[m] for m in nomes]
        self.quartil = [quartil[m] for m in nomes]
        self.cluster = [cluster[m] for m in nomes]
        self.contagens = [0] * len(nomes)
        self.ema_loss = [None] * len(nomes)
        self.ema_queda = [0.0] * len(nomes)
        self.cluster_contagens = Counter()
        self.passo = 0
        self._staticas = None
        if braco == "ALFA-0.5":
            w = [t ** -0.5 for t in self.tamanhos]
            self._staticas = _com_piso([x / sum(w) for x in w])
        elif braco == "DIFICULDADE":
            lo = min(self.scores)
            w = [(s - lo + 0.1) ** 2 for s in self.scores]
            self._staticas = _com_piso([x / sum(w) for x in w])

    def probabilidades(self):
        if self._staticas is not None:
            return self._staticas
        if self.braco == "UCB":
            logits = [
                10 * self.ema_queda[i]
                + 0.5 * math.sqrt(2 * math.log(self.passo + 2)
                                  / (self.contagens[i] + 1))
                for i in range(len(self.nomes))]
            return _com_piso(_softmax(logits, 0.5))
        if self.braco == "GRADIENTE":
            total = max(1, sum(self.cluster_contagens.values()))
            logits = [
                10 * self.ema_queda[i]
                - 0.5 * 12 * self.cluster_contagens[self.cluster[i]] / total
                for i in range(len(self.nomes))]
            return _com_piso(_softmax(logits, 0.5))
        raise ValueError(f"sem probabilidades: {self.braco}")

    def escolher(self, rng):
        self.passo += 1
        if self.braco == "ESTRATIFICADA":
            escolhidos = []
            for q in range(4):
                membros = [i for i in range(len(self.nomes))
                           if self.quartil[i] == q]
                # alvo uniforme: défice = esperado - realizado
                esperado = (self.passo * 2) / len(membros)
                ordem = sorted(
                    membros,
                    key=lambda i: (-(esperado - self.contagens[i]),
                                   rng.random()))
                escolhidos.extend(ordem[:2])
            rng.shuffle(escolhidos)
            return escolhidos
        probs = self.probabilidades()
        cum, s = [], 0.0
        for p in probs:
            s += p
            cum.append(s)
        cum[-1] = 1.0
        return [next(k for k, c in enumerate(cum) if rng.random() <= c)
                for _ in range(BATCH)]

    def atualizar(self, indices, losses):
        for i, loss in zip(indices, losses):
            self.contagens[i] += 1
            self.cluster_contagens[self.cluster[i]] += 1
            if self.ema_loss[i] is None:
                self.ema_loss[i] = loss
            else:
                queda = self.ema_loss[i] - loss
                self.ema_queda[i] = 0.9 * self.ema_queda[i] + 0.1 * queda
                self.ema_loss[i] = 0.9 * self.ema_loss[i] + 0.1 * loss


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def _inventario(modulos_treino):
    nomes = sorted(modulos_treino)
    tamanhos = {m: len(modulos_treino[m]) for m in nomes}
    bytes_mod = {m: bytes(modulos_treino[m].tolist()) for m in nomes}
    scores = scores_dificuldade(bytes_mod)
    quartil = grupos(sorted(nomes, key=lambda m: (tamanhos[m], m)), 4)
    tercil = grupos(sorted(nomes, key=lambda m: (scores[m], m)), 3)
    cluster = {m: quartil[m] * 3 + tercil[m] for m in nomes}
    return nomes, tamanhos, scores, quartil, cluster


def _manifesto(corpus, inv):
    nomes, tamanhos, scores, quartil, cluster = inv
    man = {"corpus_hash": corpus["hash_global"], "modulos": nomes,
           "tamanhos": tamanhos,
           "formula_dificuldade": FORMULA_DIFICULDADE,
           "scores": {m: round(scores[m], 6) for m in nomes},
           "quartil_tamanho": quartil, "cluster": cluster,
           "bracos": BRACOS, "seeds": SEEDS, "piso": PISO}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    inv = _inventario(modulos["treino"])
    man = _manifesto(corpus, inv)
    Path("amostragem-alt-manifesto.json").write_text(json.dumps(man, indent=1))
    print(f"PREFLIGHT modulos={len(inv[0])} hash={man['hash'][:16]}",
          flush=True)


def treinar(braco, seed, val, modulos, estado, inv):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    nomes, tamanhos, scores, quartil, cluster = inv
    modelo = base.Transformer(384, 12, 6, CTX)
    modelo.load_state_dict(copy.deepcopy(estado))
    params_m = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params_m if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params_m if p.dim() < 2], "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    politica = Politica(braco, nomes, tamanhos, scores, quartil, cluster)
    rng = random.Random(seed + 600000)
    curva = {}
    t0 = time.perf_counter()
    for passo in range(1, PASSOS + 1):
        indices = politica.escolher(rng)
        xs, ys = [], []
        for i in indices:
            m = nomes[i]
            dados = modulos["treino"][m]
            j = rng.randrange(tamanhos[m] - CTX - 1)
            xs.append(dados[j:j + CTX])
            ys.append(dados[j + 1:j + CTX + 1])
        x, y = torch.stack(xs), torch.stack(ys)
        perdas = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1),
                                 reduction="none").view(BATCH, CTX).mean(1)
        loss = perdas.mean()
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_m, 1.0)
        opt.step()
        politica.atualizar(indices, [float(v) for v in perdas.detach()])
        if passo in (200, 400, 600):
            curva[f"loss_val_{passo}"] = round(
                base.avaliar(modelo, val, BATCH, CTX), 4)
    dt = time.perf_counter() - t0
    return {"condicao": braco, "seed": seed,
            "elegivel": braco in ELEGIVEIS,
            "loss_validacao_final": curva["loss_val_600"], "curva": curva,
            "tempo_s": round(dt, 2),
            "distintos": sum(1 for c in politica.contagens if c > 0),
            "nunca_amostrados": sum(1 for c in politica.contagens if c == 0),
            "exposicao_max": max(politica.contagens)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="amostragem-alt-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "4500"))
    assert seed in SEEDS, f"seed {seed} fora de 4500-4511"
    _, val, corpus, modulos = base.carregar_corpus()
    inv = _inventario(modulos["treino"])
    man = json.loads(Path(args.manifesto).read_text())
    assert man == _manifesto(corpus, inv), "manifesto diverge"
    torch.manual_seed(seed)
    m0 = base.Transformer(384, 12, 6, CTX)
    assert sum(p.numel() for p in m0.parameters()) == 21_441_792
    estado = copy.deepcopy(m0.state_dict())
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, val, modulos, estado, inv))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "elegivel": braco in ELEGIVEIS,
                        "erro": f"{type(e).__name__}: {e}"})
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("amostragem_alt.json").write_text(json.dumps(
        {"experimento": "AMOSTRAGEM-ALT-SCREENING", "seed": seed,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
