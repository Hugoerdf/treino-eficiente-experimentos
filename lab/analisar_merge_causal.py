"""Gates confirmacao merge causal (pre-registados).

Guarda de placebo primeiro: se MERGE_RAND25 ganhar forte vs BASE
(diff <= -0,02 ou tempo-alvo geo <= 0,95), o instrumento esta
invalido (vazamento/artefato) e nada promove — foi assim que o
lote2 devia ter parado (-1,59 no placebo).
MERGE_SIM_CAUSAL avanca com tempo-alvo geo <=0,90 vs BASE, >=8/12
vitorias de tempo, diff final <=+0,005, vencer placebo (diff
<=-0,005 ou tempo-alvo <=0,97x) e censura <=2. Morre diff>+0,03.
MERGE_SIM25 (selecao global nao-causal) nunca promove: teto
sinal_nao_causal.
"""
import glob, json, math, statistics

N_SEEDS = 12


def _geo(v):
    return math.exp(statistics.mean(math.log(x) for x in v))


def _resumo(pares):
    diffs = [p["diff"] for p in pares]
    alvo = [p["razao_tempo_alvo"] for p in pares
            if p["razao_tempo_alvo"] is not None]
    return {
        "n": len(pares),
        "diff_medio": round(statistics.mean(diffs), 6),
        "vitorias": sum(1 for d in diffs if d < 0),
        "razao_tempo_mediana": round(statistics.median(
            p["razao_tempo"] for p in pares), 4),
        "razao_tempo_alvo_geo": (round(_geo(alvo), 4)
                                 if alvo else None),
        "vitorias_tempo_alvo": sum(1 for r in alvo if r < 1),
        "censurados_alvo": len(pares) - len(alvo),
        "diffs": [round(d, 4) for d in diffs]}


def gate(pares_base, pares_placebo, causal=True):
    if len(pares_base) != N_SEEDS:
        return {"n": len(pares_base), "veredito": "incompleto"}
    g = _resumo(pares_base)
    gp = _resumo(pares_placebo)
    g["diff_vs_placebo"] = gp["diff_medio"]
    g["razao_tempo_alvo_vs_placebo"] = gp["razao_tempo_alvo_geo"]
    vence = (gp["diff_medio"] <= -0.005
             or (gp["razao_tempo_alvo_geo"] is not None
                 and gp["razao_tempo_alvo_geo"] <= 0.97))
    forte = (g["razao_tempo_alvo_geo"] is not None
             and g["razao_tempo_alvo_geo"] <= 0.90
             and g["vitorias_tempo_alvo"] >= 8
             and g["diff_medio"] <= 0.005 and vence)
    if g["diff_medio"] > 0.03:
        g["veredito"] = "morre"
    elif g["censurados_alvo"] > 2:
        g["veredito"] = "inconclusivo_censura"
    elif forte and causal:
        g["veredito"] = "avanca"
    elif forte:
        g["veredito"] = "sinal_nao_causal"
    elif (g["razao_tempo_alvo_geo"] is not None
          and g["razao_tempo_alvo_geo"] <= 0.95
          and g["diff_medio"] <= 0.010):
        g["veredito"] = "sinal" if causal else "sinal_nao_causal"
    else:
        g["veredito"] = "nao_avanca"
    return g


def placebo_invalido(pares_placebo_base):
    if len(pares_placebo_base) != N_SEEDS:
        return True
    g = _resumo(pares_placebo_base)
    return (g["diff_medio"] <= -0.02
            or (g["razao_tempo_alvo_geo"] is not None
                and g["razao_tempo_alvo_geo"] <= 0.95))


def _pares(por_seed, braco, pai):
    pares = []
    for seed in sorted(por_seed):
        r = por_seed[seed]
        if "erro" in r.get(braco, {}) or "erro" in r.get(pai, {}):
            continue
        a, b = r[braco], r[pai]
        razao = None
        if a.get("tempo_alvo_s") and b.get("tempo_alvo_s"):
            razao = a["tempo_alvo_s"] / b["tempo_alvo_s"]
        pares.append({"diff": a["loss_validacao_final"]
                      - b["loss_validacao_final"],
                      "razao_tempo": a["tempo_total_s"]
                      / b["tempo_total_s"],
                      "razao_tempo_alvo": razao})
    return pares


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/merge-causal.json",
                              recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x
                               for x in d["resultados"]}
    invalido = placebo_invalido(
        _pares(por_seed, "MERGE_RAND25", "BASE"))
    out = {"placebo_invalido": invalido, "bracos": {}}
    out["bracos"]["MERGE_RAND25"] = _resumo(
        _pares(por_seed, "MERGE_RAND25", "BASE")) \
        if len(_pares(por_seed, "MERGE_RAND25", "BASE")) == N_SEEDS \
        else {"veredito": "incompleto"}
    out["bracos"]["MERGE_SIM25"] = gate(
        _pares(por_seed, "MERGE_SIM25", "BASE"),
        _pares(por_seed, "MERGE_SIM25", "MERGE_RAND25"),
        causal=False)
    out["bracos"]["MERGE_SIM_CAUSAL"] = gate(
        _pares(por_seed, "MERGE_SIM_CAUSAL", "BASE"),
        _pares(por_seed, "MERGE_SIM_CAUSAL", "MERGE_RAND25"),
        causal=True)
    if invalido:
        out["veredito"] = "invalido_placebo"
        out["finalistas"] = []
    elif any(g.get("veredito") == "incompleto"
             for g in out["bracos"].values()):
        out["veredito"] = "incompleto"
        out["finalistas"] = []
    else:
        fin = [b for b, g in out["bracos"].items()
               if g.get("veredito") == "avanca"]
        out["finalistas"] = fin
        out["veredito"] = "finalistas" if fin else "sem_finalista"
    print(json.dumps(out))


if __name__ == "__main__":
    main()
