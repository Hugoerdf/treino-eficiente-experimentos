"""Gates teorias lote 2 (dados/objetivo), pre-registados.

DEDUP/DIV vs RAND50 (primario) com guarda vs BASE: avanca com
diff <= -0,010, >=8/12 vitorias, tempo total (prep incluida)
<= 1,10x vs RAND50 e diff vs BASE <= +0,005; OU tempo-ate-alvo
(loss<=2,50) geo <= 0,90x vs RAND50 com as mesmas guardas.
Morre com diff vs RAND50 >= +0,005.
MERGE_SIM25 vs BASE: avanca com tempo-ate-alvo geo <= 0,90,
>=8/12 vitorias de tempo, diff final <= +0,005 e vencer o placebo
MERGE_RAND25 (diff <= -0,005 ou tempo-ate-alvo <= 0,97x do
placebo). Morre com diff > +0,03. Censura >2 pares = inconclusivo.
FFN_RELU2/FFN_TOPK50 vs BASE: avanca_qualidade com diff <= -0,010
e >=8/12; avanca_kernel (so proxima etapa) com q <= 0,50 e
diff <= +0,005. Morre com diff > +0,02 (TOPK) ou q > 0,70 (RELU2,
sem esparsidade). Tempo denso nao e claim de velocidade.
"""
import glob, json, math, statistics

N_SEEDS = 12


def _geo(valores):
    return math.exp(statistics.mean(math.log(v) for v in valores))


def _resumo_pares(pares):
    """pares: dicts com diff, razao_tempo, razao_tempo_alvo|None."""
    diffs = [p["diff"] for p in pares]
    razoes_alvo = [p["razao_tempo_alvo"] for p in pares
                   if p["razao_tempo_alvo"] is not None]
    return {
        "n": len(pares),
        "diff_medio": round(statistics.mean(diffs), 6),
        "vitorias": sum(1 for d in diffs if d < 0),
        "razao_tempo_mediana": round(statistics.median(
            p["razao_tempo"] for p in pares), 4),
        "razao_tempo_alvo_geo": (round(_geo(razoes_alvo), 4)
                                 if razoes_alvo else None),
        "vitorias_tempo_alvo": sum(
            1 for r in razoes_alvo if r < 1),
        "censurados_alvo": len(pares) - len(razoes_alvo),
        "diffs": [round(d, 4) for d in diffs]}


def gate_dados(pares_rand, pares_base):
    if len(pares_rand) != N_SEEDS or len(pares_base) != N_SEEDS:
        return {"n": len(pares_rand), "veredito": "incompleto"}
    g = _resumo_pares(pares_rand)
    gb = _resumo_pares(pares_base)
    g["diff_vs_base"] = gb["diff_medio"]
    g["razao_tempo_vs_base"] = gb["razao_tempo_mediana"]
    if g["diff_medio"] >= 0.005:
        g["veredito"] = "morre"
    elif (g["diff_vs_base"] <= 0.005
          and g["razao_tempo_mediana"] <= 1.10
          and ((g["diff_medio"] <= -0.010 and g["vitorias"] >= 8)
               or (g["censurados_alvo"] <= 2
                   and g["razao_tempo_alvo_geo"] is not None
                   and g["razao_tempo_alvo_geo"] <= 0.90
                   and g["vitorias_tempo_alvo"] >= 8))):
        g["veredito"] = "avanca"
    elif g["diff_medio"] <= -0.005 and g["vitorias"] >= 8:
        g["veredito"] = "sinal"
    else:
        g["veredito"] = "nao_avanca"
    return g


def gate_merge(pares_base, pares_placebo):
    if len(pares_base) != N_SEEDS or len(pares_placebo) != N_SEEDS:
        return {"n": len(pares_base), "veredito": "incompleto"}
    g = _resumo_pares(pares_base)
    gp = _resumo_pares(pares_placebo)
    g["diff_vs_placebo"] = gp["diff_medio"]
    g["razao_tempo_alvo_vs_placebo"] = gp["razao_tempo_alvo_geo"]
    vence_placebo = (
        gp["diff_medio"] <= -0.005
        or (gp["razao_tempo_alvo_geo"] is not None
            and gp["razao_tempo_alvo_geo"] <= 0.97))
    if g["diff_medio"] > 0.03:
        g["veredito"] = "morre"
    elif g["censurados_alvo"] > 2:
        g["veredito"] = "inconclusivo_censura"
    elif (g["razao_tempo_alvo_geo"] is not None
          and g["razao_tempo_alvo_geo"] <= 0.90
          and g["vitorias_tempo_alvo"] >= 8
          and g["diff_medio"] <= 0.005 and vence_placebo):
        g["veredito"] = "avanca"
    elif (g["razao_tempo_alvo_geo"] is not None
          and g["razao_tempo_alvo_geo"] <= 0.95
          and g["diff_medio"] <= 0.010):
        g["veredito"] = "sinal"
    else:
        g["veredito"] = "nao_avanca"
    return g


def gate_ffn(pares, qs, braco):
    if len(pares) != N_SEEDS:
        return {"n": len(pares), "veredito": "incompleto"}
    g = _resumo_pares(pares)
    g["q_ativo_mediano"] = round(statistics.median(qs), 4)
    if braco == "FFN_RELU2" and g["q_ativo_mediano"] > 0.70:
        g["veredito"] = "morre_sem_esparsidade"
    elif g["diff_medio"] > 0.02:
        g["veredito"] = "morre"
    elif g["diff_medio"] <= -0.010 and g["vitorias"] >= 8:
        g["veredito"] = "avanca_qualidade"
    elif g["q_ativo_mediano"] <= 0.50 and g["diff_medio"] <= 0.005:
        g["veredito"] = "avanca_kernel"
    elif g["diff_medio"] <= -0.005 and g["vitorias"] >= 8:
        g["veredito"] = "sinal"
    else:
        g["veredito"] = "nao_avanca"
    return g


def _pares(por_seed, braco, pai):
    pares = []
    for seed in sorted(por_seed):
        r = por_seed[seed]
        if "erro" in r.get(braco, {}) or "erro" in r.get(pai, {}):
            continue
        a, b = r[braco], r[pai]
        razao_alvo = None
        if a.get("tempo_alvo_s") and b.get("tempo_alvo_s"):
            razao_alvo = a["tempo_alvo_s"] / b["tempo_alvo_s"]
        pares.append({
            "diff": a["loss_validacao_final"]
                    - b["loss_validacao_final"],
            "razao_tempo": a["tempo_total_s"] / b["tempo_total_s"],
            "razao_tempo_alvo": razao_alvo})
    return pares


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/teorias-lote2.json", recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x
                               for x in d["resultados"]}
    out = {"bracos": {}}
    for braco in ("DEDUP", "DIV"):
        out["bracos"][braco] = gate_dados(
            _pares(por_seed, braco, "RAND50"),
            _pares(por_seed, braco, "BASE"))
    out["bracos"]["MERGE_SIM25"] = gate_merge(
        _pares(por_seed, "MERGE_SIM25", "BASE"),
        _pares(por_seed, "MERGE_SIM25", "MERGE_RAND25"))
    out["bracos"]["MERGE_RAND25"] = gate_merge(
        _pares(por_seed, "MERGE_RAND25", "BASE"),
        _pares(por_seed, "MERGE_RAND25", "MERGE_RAND25"))
    out["bracos"]["MERGE_RAND25"]["nota"] = \
        "placebo: veredito nao promove, so referencia"
    for braco in ("FFN_RELU2", "FFN_TOPK50"):
        qs = [por_seed[s][braco]["diagnosticos"]["q_ativo_medio"]
              for s in sorted(por_seed)
              if "erro" not in por_seed[s].get(braco, {})]
        out["bracos"][braco] = gate_ffn(
            _pares(por_seed, braco, "BASE"), qs, braco)
    avancam = [b for b, g in out["bracos"].items()
               if g["veredito"].startswith("avanca")
               and b != "MERGE_RAND25"]
    if any(g["veredito"] == "incompleto"
           for g in out["bracos"].values()):
        out["veredito"] = "incompleto"
    else:
        out["veredito"] = "finalistas" if avancam else "sem_finalista"
    out["finalistas"] = avancam
    print(json.dumps(out))


if __name__ == "__main__":
    main()
