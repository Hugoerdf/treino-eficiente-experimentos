"""Gate execucao/geometria: cada elegivel vs BASE pareado (12 seeds).

Avanca se: mediana razao tempo-ate-alvo <=0,90, >=8/12 vitorias de
tempo, mediana razao tokens-ate-alvo <=1,10 e loss final media nao
pior que BASE +0,005. Forte: razao tempo <=0,75.

Censura (alvo 2,55 nao alcancado no orcamento):
  braco censurado, BASE alcancou -> razao penalizada
      tempo_total_braco / tempo_alvo_base, derrota;
  braco alcancou, BASE censurado -> razao limite
      tempo_alvo_braco / tempo_total_base, vitoria;
  ambos censurados -> par invalido para tempo/tokens.
Erro/divergencia: >2 seeds com erro rejeita o braco; erro no BASE
torna a seed invalida (controlo). <10 pares validos = incompleto.
Da familia batch (B4/B16/B32) so avanca o melhor tempo; THREADS4 e
COMPILE sao independentes.
"""
import glob, json, statistics

CONTROLO = "BASE"
ELEGIVEIS = ["B4", "B16", "B32", "THREADS4", "COMPILE"]
FAMILIA_BATCH = ["B4", "B16", "B32"]


def _razoes_par(braco, base):
    """(razao_tempo, razao_tokens, vitoria) ou None se par invalido.
    Razao de tokens so existe quando ambos alcancaram; nos casos de
    censura unilateral usa-se o limite declarado (orcamento/alvo)."""
    if braco["alcancou"] and base["alcancou"]:
        rt = braco["tempo_ate_alvo_s"] / base["tempo_ate_alvo_s"]
        rk = braco["tokens_ate_alvo"] / base["tokens_ate_alvo"]
        return rt, rk, rt < 1.0
    if not braco["alcancou"] and base["alcancou"]:
        rt = braco["tempo_total_s"] / base["tempo_ate_alvo_s"]
        rk = braco["tokens_total"] / base["tokens_ate_alvo"]
        return rt, rk, False
    if braco["alcancou"] and not base["alcancou"]:
        rt = braco["tempo_ate_alvo_s"] / base["tempo_total_s"]
        rk = braco["tokens_ate_alvo"] / base["tokens_total"]
        return rt, rk, True
    return None


def gate_arm(pares, diffs_loss, n_erros, n_seeds=12):
    """pares: lista de (razao_tempo, razao_tokens, vitoria) validos;
    diffs_loss: loss_final braco-BASE nas seeds sem erro."""
    if n_erros > 2:
        return {"veredito": "rejeitado_erros", "n_erros": n_erros,
                "n_pares": len(pares)}
    if len(pares) < 10 or len(diffs_loss) < 10:
        return {"veredito": "incompleto", "n_erros": n_erros,
                "n_pares": len(pares), "n_loss": len(diffs_loss)}
    razao_tempo = statistics.median(p[0] for p in pares)
    razao_tokens = statistics.median(p[1] for p in pares)
    vitorias = sum(1 for p in pares if p[2])
    diff_loss = statistics.mean(diffs_loss)
    passa = (razao_tempo <= 0.90 and vitorias >= 8
             and razao_tokens <= 1.10 and diff_loss <= 0.005)
    return {"veredito": "avanca" if passa else "nao_avanca",
            "forte": bool(passa and razao_tempo <= 0.75),
            "razao_tempo_mediana": round(razao_tempo, 4),
            "razao_tokens_mediana": round(razao_tokens, 4),
            "vitorias": vitorias, "n_pares": len(pares),
            "n_erros": n_erros,
            "diff_loss_medio": round(diff_loss, 6)}


def gate(por_braco):
    """por_braco: {braco: (pares, diffs_loss, n_erros)}"""
    res = {b: gate_arm(*por_braco[b]) for b in ELEGIVEIS}
    if any(r["veredito"] == "incompleto" for r in res.values()):
        return {"veredito": "incompleto", "bracos": res}
    aprovados = [b for b in ELEGIVEIS
                 if res[b]["veredito"] == "avanca"]
    batch_ok = [b for b in aprovados if b in FAMILIA_BATCH]
    finalistas = [b for b in aprovados if b not in FAMILIA_BATCH]
    if batch_ok:
        finalistas.append(min(
            batch_ok, key=lambda b: res[b]["razao_tempo_mediana"]))
    finalistas.sort(key=lambda b: res[b]["razao_tempo_mediana"])
    return {"veredito": "finalistas" if finalistas else "sem_finalista",
            "finalistas": finalistas, "bracos": res}


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/execucao_precisao.json",
                              recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x
                               for x in d["resultados"]}
    por_braco = {}
    for braco in ELEGIVEIS:
        pares, diffs, erros = [], [], 0
        for seed in sorted(por_seed):
            r = por_seed[seed]
            if "erro" in r.get(CONTROLO, {}):
                continue
            if "erro" in r.get(braco, {}):
                erros += 1
                continue
            diffs.append(r[braco]["loss_validacao_final"]
                         - r[CONTROLO]["loss_validacao_final"])
            par = _razoes_par(r[braco], r[CONTROLO])
            if par is not None:
                pares.append(par)
        por_braco[braco] = (pares, diffs, erros)
    out = gate(por_braco)
    out["seeds"] = sorted(por_seed)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
