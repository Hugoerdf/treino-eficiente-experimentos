"""Gate screening amostragem-alt: cada elegivel vs ALFA-0.5 pareado."""
import glob, json, statistics

CONTROLO = "ALFA-0.5"
ELEGIVEIS = ["DIFICULDADE", "ESTRATIFICADA", "UCB", "GRADIENTE"]


def gate_arm(diffs, razoes_tempo):
    n = len(diffs)
    if n != 12:
        return {"n": n, "veredito": "incompleto"}
    m = statistics.mean(diffs)
    v = sum(1 for d in diffs if d < 0)
    tempo = statistics.mean(razoes_tempo)
    avanca = m <= -0.010 and v >= 8 and tempo <= 1.05
    return {"n": n, "diff_medio": round(m, 6), "vitorias": v,
            "tempo_razao": round(tempo, 4),
            "veredito": "avanca" if avanca else "nao_avanca"}


def gate(por_braco):
    """por_braco: {braco: (diffs, razoes_tempo)} -> veredito familia."""
    res = {b: gate_arm(d, t) for b, (d, t) in por_braco.items()}
    if any(r["veredito"] == "incompleto" for r in res.values()):
        return {"veredito": "incompleto", "bracos": res}
    avancam = sorted((b for b in ELEGIVEIS
                      if res[b]["veredito"] == "avanca"),
                     key=lambda b: res[b]["diff_medio"])[:2]
    melhor = min(res[b]["diff_medio"] for b in ELEGIVEIS)
    if avancam:
        ver = "finalistas"
    elif melhor > -0.005:
        ver = "rejeita_familia"
    else:
        ver = "sem_finalista"
    return {"veredito": ver, "finalistas": avancam, "bracos": res}


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/amostragem_alt.json", recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x for x in d["resultados"]}
    por_braco = {}
    for braco in ELEGIVEIS:
        diffs, razoes = [], []
        for seed in sorted(por_seed):
            r = por_seed[seed]
            if "erro" in r.get(braco, {}) or "erro" in r.get(CONTROLO, {}):
                continue
            diffs.append(r[braco]["loss_validacao_final"]
                         - r[CONTROLO]["loss_validacao_final"])
            razoes.append(r[braco]["tempo_s"] / r[CONTROLO]["tempo_s"])
        por_braco[braco] = (diffs, razoes)
    out = gate(por_braco)
    out["diffs"] = {b: [round(x, 4) for x in d]
                    for b, (d, _) in por_braco.items()}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
