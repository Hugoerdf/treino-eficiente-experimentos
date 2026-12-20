"""Curriculo camada 2 (ajustado 2026-12-20 as condicoes ChatGPT,
NAO lancado).

Pergunta: ORDEM de exposicao (facil->dificil) melhora loss a 600
passos quando a exposicao e EXATAMENTE a mesma, amostra a amostra?
Bracos (6, mesmo job/runner, seeds 600-611, ordem rodada):
  FIXO      alfa -0,5 global, ctx128 (referencia pratica, RNG proprio)
  YOKE      batches canonicos na ordem original aleatoria
  CURR-DIF  MESMOS batches canonicos permutados facil->dificil
  ANTI-DIF  MESMOS batches canonicos permutados dificil->facil
  CURR-TAM  MESMOS batches permutados pequeno->grande
            (DIAGNOSTICO do mecanismo Alfa-Passo; NAO ELEGIVEL
            para avanco, declarado antes)
  CURR-CTX  alfa -0,5 global, ctx 32/64/128 por fase, RNG proprio,
            orcamento explicito abaixo (eficiencia, nao ordem)

Batches canonicos por seed: 600 batches x 8 amostras (modulo,
offset) gerados uma vez com distribuicao YOKE (massa 1/3 por
tercil de dificuldade, dentro do tercil p_i prop. B_i^-0,5).
YOKE/CURR-DIF/ANTI-DIF/CURR-TAM consomem exatamente os mesmos
batches, so a ordem muda: exposicao exata por amostra, modulo e
tercil identica nos quatro (assert no codigo, hash canonico no
JSON). Permutacao estratificada: batches ordenados por
dificuldade media, divididos em 3 grupos de rank de 200; CURR
aloca fase1 100/60/40, fase2 60/80/60, fase3 40/60/100
(facil/medio/dificil de rank), ANTI o inverso, CURR-TAM igual a
CURR mas rank por tamanho medio. Dentro de grupo/fase, ordem
baralhada com RNG de permutacao separado.

RNG separados por finalidade (nunca partilhados entre bracos):
  init modelo      torch.manual_seed(seed)
  canonico         Random(seed+200000)  modulo+offset canonicos
  permutacao       Random(seed+300000)  alocacao/ordem nas fases
  FIXO             Random(seed+400000)
  CURR-CTX         Random(seed+500000)
  avaliacao tercis torch Generator 1234 fixo (diagnostico)

Dificuldade: formula congelada FORMULA_DIFICULDADE (hash no
manifesto); score = media dos z-scores entre modulos de treino de
entropia de bytes/8, fracao de bytes unicos e razao zlib nivel 6.
Tercis contiguos por (score, nome). Preflight sela formula,
componentes, scores e tercis por hash; matriz recalcula e aborta
em qualquer mismatch. Sem validacao/modelo/loss na dificuldade.

CURR-CTX orcamento explicito: mesmos 600 passos x batch8, ctx
32/64/128 em fases de 200. Tokens 358.400 vs 614.400 do ctx128
(58,3%); proxy FLOPs atencao sum(ctx^2) 4.300.800 vs 9.830.400
(43,8%); FLOPs lineares proporcionais aos tokens (58,3%). NAO e
comparacao token-equivalente: e mesma contagem de passos com
menos computacao; gate exige loss nao-inferior e tempo <=0,80x.
Modelo 21,4M (d384, 12 camadas, 6 cabecas, ctx128, batch8),
FP32, AdamW lr1e-3 constante betas0,9/0,95 wd0,1/0 clip1,0.
Erro num braco nao apaga os outros.
"""
import argparse, copy, hashlib, json, math, os, random, time, zlib
from collections import Counter
from pathlib import Path

PASSOS, BATCH, CTX, ALFA = 600, 8, 128, -0.5
SEEDS = list(range(600, 612))
BRACOS = ["FIXO", "YOKE", "CURR-DIF", "ANTI-DIF", "CURR-TAM", "CURR-CTX"]
ELEGIVEIS = ["CURR-DIF", "CURR-CTX"]  # CURR-TAM diagnostico, nunca avanca
CANONICOS = ["YOKE", "CURR-DIF", "ANTI-DIF", "CURR-TAM"]
ALOC_CURR = [(100, 60, 40), (60, 80, 60), (40, 60, 100)]
ALOC_ANTI = list(reversed(ALOC_CURR))
CTX_FASES = [32, 64, 128]
ORCAMENTO_CTX = {
    "passos": PASSOS, "batch": BATCH, "ctx_fases": CTX_FASES,
    "tokens_ctx": BATCH * 200 * sum(CTX_FASES),
    "tokens_ref128": BATCH * PASSOS * CTX,
    "razao_tokens": (BATCH * 200 * sum(CTX_FASES)) / (BATCH * PASSOS * CTX),
    "proxy_atencao_ctx": 200 * sum(c * c for c in CTX_FASES),
    "proxy_atencao_ref": PASSOS * CTX * CTX,
}
ORCAMENTO_CTX["razao_atencao"] = (ORCAMENTO_CTX["proxy_atencao_ctx"]
                                  / ORCAMENTO_CTX["proxy_atencao_ref"])
FORMULA_DIFICULDADE = (
    "score(m)=mean_k z_k(m); k em {entropia_bytes/8, "
    "fracao_bytes_unicos/256, len(zlib.compress(dados,6))/len(dados)}; "
    "z entre modulos de treino (media e sd populacional); "
    "tercil por ordem (score, nome), grupos contiguos iguais")


def fase_de(passo):
    return min(2, (passo - 1) // 200)


def ctx_de(braco, passo):
    return CTX_FASES[fase_de(passo)] if braco == "CURR-CTX" else CTX


def componentes_dificuldade(dados: bytes):
    n = len(dados)
    cont = Counter(dados)
    entropia = -sum((c / n) * math.log2(c / n) for c in cont.values()) / 8
    unicos = len(cont) / 256
    razao_zlib = len(zlib.compress(dados, 6)) / n
    return entropia, unicos, razao_zlib


def scores_dificuldade(modulos_bytes):
    nomes = sorted(modulos_bytes)
    comps = {m: componentes_dificuldade(modulos_bytes[m]) for m in nomes}
    scores = {m: 0.0 for m in nomes}
    params = []
    for k in range(3):
        vals = [comps[m][k] for m in nomes]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        params.append({"media": round(mu, 8), "sd_populacional": round(sd, 8)})
        for m in nomes:
            scores[m] += (comps[m][k] - mu) / sd / 3
    return scores, comps, params


def tercis(ordenados):
    n = len(ordenados)
    return {m: min(2, (3 * i) // n) for i, m in enumerate(ordenados)}


def probabilidades_yoke(nomes, tamanhos, tercil):
    soma = [0.0, 0.0, 0.0]
    for m in nomes:
        soma[tercil[m]] += tamanhos[m] ** ALFA
    return [(1 / 3) * tamanhos[m] ** ALFA / soma[tercil[m]] for m in nomes]


def probabilidades_fixo(nomes, tamanhos):
    w = [tamanhos[m] ** ALFA for m in nomes]
    s = sum(w)
    return [x / s for x in w]


def _cum(probs):
    cum, s = [], 0.0
    for p in probs:
        s += p
        cum.append(s)
    cum[-1] = 1.0
    return cum


def gerar_canonicos(seed, nomes, tamanhos, tercil_dif):
    rng = random.Random(seed + 200000)
    cum = _cum(probabilidades_yoke(nomes, tamanhos, tercil_dif))
    batches = []
    for _ in range(PASSOS):
        batch = []
        for _ in range(BATCH):
            u = rng.random()
            i = next(k for k, c in enumerate(cum) if u <= c)
            m = nomes[i]
            j = rng.randrange(tamanhos[m] - CTX - 1)
            batch.append((m, j))
        batches.append(tuple(batch))
    return batches


def hash_canonico(batches):
    return hashlib.sha256(json.dumps(
        [[list(a) for a in b] for b in batches]).encode()).hexdigest()


def permutar(batches, chave, alocacao, rng):
    ordem_rank = sorted(range(len(batches)),
                        key=lambda i: (chave(batches[i]), i))
    grupos = [ordem_rank[k * 200:(k + 1) * 200] for k in range(3)]
    for g in grupos:
        rng.shuffle(g)
    fases, pos = [], [0, 0, 0]
    for f in range(3):
        fase = []
        for k in range(3):
            n = alocacao[f][k]
            fase.extend(grupos[k][pos[k]:pos[k] + n])
            pos[k] += n
        rng.shuffle(fase)
        fases.append(fase)
    seq = [i for fase in fases for i in fase]
    assert sorted(seq) == list(range(len(batches))), "permutacao nao bijetiva"
    return seq


def sequencias(seed, batches, scores, tamanhos):
    dif = lambda b: sum(scores[m] for m, _ in b) / len(b)
    tam = lambda b: sum(math.log(tamanhos[m]) for m, _ in b) / len(b)
    return {
        "YOKE": list(range(len(batches))),
        "CURR-DIF": permutar(batches, dif, ALOC_CURR,
                             random.Random(seed + 300000)),
        "ANTI-DIF": permutar(batches, dif, ALOC_ANTI,
                             random.Random(seed + 300000)),
        "CURR-TAM": permutar(batches, tam, ALOC_CURR,
                             random.Random(seed + 300000)),
    }


def exposicao(batches, seq):
    por_modulo, por_amostra = Counter(), Counter()
    for i in seq:
        for amostra in batches[i]:
            por_modulo[amostra[0]] += 1
            por_amostra[amostra] += 1
    return por_modulo, por_amostra


def ordem_bracos(seed):
    r = seed % len(BRACOS)
    return BRACOS[r:] + BRACOS[:r]


def hash_manifesto(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _inventario(modulos_treino):
    nomes = sorted(modulos_treino)
    tamanhos = {m: len(modulos_treino[m]) for m in nomes}
    bytes_mod = {m: bytes(modulos_treino[m].tolist()) for m in nomes}
    scores, comps, params = scores_dificuldade(bytes_mod)
    tercil_dif = tercis(sorted(nomes, key=lambda m: (scores[m], m)))
    tercil_tam = tercis(sorted(nomes, key=lambda m: (tamanhos[m], m)))
    return nomes, tamanhos, scores, comps, params, tercil_dif, tercil_tam


def _manifesto(corpus, inv):
    nomes, tamanhos, scores, comps, params, td, tt = inv
    xs = [math.log(tamanhos[m]) for m in nomes]
    ys = [scores[m] for m in nomes]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    corr = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / math.sqrt(sum((x - mx) ** 2 for x in xs)
                        * sum((y - my) ** 2 for y in ys)))
    man = {"corpus_hash": corpus["hash_global"], "modulos": nomes,
           "tamanhos": tamanhos,
           "formula_dificuldade": FORMULA_DIFICULDADE,
           "formula_hash": hashlib.sha256(
               FORMULA_DIFICULDADE.encode()).hexdigest(),
           "componentes": {m: [round(c, 8) for c in comps[m]] for m in nomes},
           "parametros_z": params,
           "scores": {m: round(scores[m], 6) for m in nomes},
           "tercil_dificuldade": td, "tercil_tamanho": tt,
           "corr_logtamanho_dificuldade": round(corr, 4),
           "contagem_tercis_dif": [sum(1 for m in nomes if td[m] == k)
                                   for k in range(3)],
           "contagem_tercis_tam": [sum(1 for m in nomes if tt[m] == k)
                                   for k in range(3)]}
    man["hash"] = hash_manifesto(man)
    return man


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    inv = _inventario(modulos["treino"])
    man = _manifesto(corpus, inv)
    Path("curriculo-manifesto.json").write_text(json.dumps(man, indent=1))
    print(f"PREFLIGHT modulos={len(inv[0])} "
          f"corr={man['corr_logtamanho_dificuldade']:.3f} "
          f"formula_hash={man['formula_hash'][:16]} hash={man['hash'][:16]}",
          flush=True)


def _avaliar_tercis(modelo, modulos_val, tercil_val):
    import torch
    import torch.nn.functional as F
    perdas = {0: [], 1: [], 2: []}
    modelo.eval()
    with torch.no_grad():
        for m in sorted(modulos_val):
            dados = modulos_val[m]
            if len(dados) <= CTX + 1 or m not in tercil_val:
                continue
            g = torch.Generator().manual_seed(1234)
            for _ in range(4):
                j = int(torch.randint(len(dados) - CTX - 1, (1,), generator=g))
                x = dados[j:j + CTX].unsqueeze(0)
                y = dados[j + 1:j + CTX + 1].unsqueeze(0)
                perdas[tercil_val[m]].append(
                    F.cross_entropy(modelo(x).view(-1, 256), y.view(-1)).item())
    modelo.train()
    return {f"loss_val_tercil{k}": (round(sum(v) / len(v), 4) if v else None)
            for k, v in perdas.items()}


def _stats_fases(batches, seq, scores, tercil_dif):
    stats = []
    for f in range(3):
        ids = seq[f * 200:(f + 1) * 200]
        amostras = [a for i in ids for a in batches[i]]
        stats.append({
            "dificuldade_media": round(
                sum(scores[m] for m, _ in amostras) / len(amostras), 4),
            "amostras_por_tercil": [
                sum(1 for m, _ in amostras if tercil_dif[m] == k)
                for k in range(3)]})
    return stats


def treinar(braco, seed, val, modulos, estado, inv, tercil_val,
            batches=None, seq=None):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    nomes, tamanhos, scores, comps, params, td, tt = inv
    modelo = base.Transformer(384, 12, 6, CTX)
    modelo.load_state_dict(copy.deepcopy(estado))
    params_m = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params_m if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params_m if p.dim() < 2], "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    rng = None
    cum = None
    if braco == "FIXO":
        rng = random.Random(seed + 400000)
        cum = _cum(probabilidades_fixo(nomes, tamanhos))
    elif braco == "CURR-CTX":
        rng = random.Random(seed + 500000)
        cum = _cum(probabilidades_fixo(nomes, tamanhos))
    contagens, curva, tokens = Counter(), {}, 0
    t0 = time.perf_counter()
    for passo in range(1, PASSOS + 1):
        ctx = ctx_de(braco, passo)
        if braco in CANONICOS:
            amostras = batches[seq[passo - 1]]
        else:
            amostras = []
            for _ in range(BATCH):
                u = rng.random()
                i = next(k for k, c in enumerate(cum) if u <= c)
                m = nomes[i]
                amostras.append((m, rng.randrange(tamanhos[m] - ctx - 1)))
        xs, ys = [], []
        for m, j in amostras:
            contagens[m] += 1
            dados = modulos["treino"][m]
            xs.append(dados[j:j + ctx])
            ys.append(dados[j + 1:j + ctx + 1])
        x, y = torch.stack(xs), torch.stack(ys)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_m, 1.0)
        opt.step()
        tokens += BATCH * ctx
        if passo in (200, 400, 600):
            curva[f"loss_val_{passo}"] = round(
                base.avaliar(modelo, val, BATCH, CTX), 4)
    dt = time.perf_counter() - t0
    res = {"condicao": braco, "seed": seed,
           "elegivel": braco in ELEGIVEIS,
           "loss_validacao_final": curva["loss_val_600"], "curva": curva,
           "tempo_s": round(dt, 2), "tokens": tokens,
           "distintos": len(contagens),
           "nunca_amostrados": len(nomes) - len(contagens),
           **_avaliar_tercis(modelo, modulos["validacao"], tercil_val)}
    if braco in CANONICOS:
        res["hash_canonico"] = hash_canonico(batches)
        res["fases"] = _stats_fases(batches, seq, scores, td)
    if braco == "CURR-CTX":
        res["orcamento"] = ORCAMENTO_CTX
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto", default="curriculo-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "600"))
    assert seed in SEEDS, f"seed {seed} fora de 600-611"
    _, val, corpus, modulos = base.carregar_corpus()
    inv = _inventario(modulos["treino"])
    nomes, tamanhos, scores, comps, params, td, tt = inv
    man = json.loads(Path(args.manifesto).read_text())
    esperado = _manifesto(corpus, inv)
    assert man == esperado, "manifesto diverge (formula/scores/tercis/hash)"
    val_bytes = {m: bytes(modulos["validacao"][m].tolist())
                 for m in sorted(modulos["validacao"])}
    vscores, _, _ = scores_dificuldade(val_bytes)
    tercil_val = tercis(sorted(val_bytes, key=lambda m: (vscores[m], m)))
    batches = gerar_canonicos(seed, nomes, tamanhos, td)
    seqs = sequencias(seed, batches, scores, tamanhos)
    ref_mod, ref_amo = exposicao(batches, seqs["YOKE"])
    for braco in CANONICOS:
        pm, pa = exposicao(batches, seqs[braco])
        assert pm == ref_mod and pa == ref_amo, f"exposicao diverge {braco}"
    torch.manual_seed(seed)
    m0 = base.Transformer(384, 12, 6, CTX)
    assert sum(p.numel() for p in m0.parameters()) == 21_441_792
    estado = copy.deepcopy(m0.state_dict())
    ordem = ordem_bracos(seed)
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, val, modulos, estado, inv,
                               tercil_val, batches, seqs.get(braco)))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "elegivel": braco in ELEGIVEIS,
                        "erro": f"{type(e).__name__}: {e}"})
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("curriculo.json").write_text(json.dumps(
        {"experimento": "CURRICULO-CAMADA2", "seed": seed, "ordem": ordem,
         "corpus_hash": corpus["hash_global"], "manifesto_hash": man["hash"],
         "formula_hash": man["formula_hash"],
         "hash_canonico": hash_canonico(batches),
         "orcamento_ctx": ORCAMENTO_CTX,
         "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
