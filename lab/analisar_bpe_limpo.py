"""Gate BPE limpo: vocabs vs byte256 ancora do mesmo job/seed.

Gates FREEZE 2026-12-20 inalterados: avanca se sup95(d)<-0,005 E
tempo-ate-2,60 geo<=0,9x E Holm(4 primarios) p<0,05; max 2.
bpe4096-ctx128 e secundario (reportado, nao avanca). Ancora byte256
repetida nos 3 grupos tem de reproduzir a mesma loss por seed
(tolerancia 1e-4): divergencia = nao-determinismo registado.
"""
import glob, json, statistics

from bpe_limpo import PRIMARIOS, gate_bpe, holm, p_t_unilateral_menor_zero

SECUNDARIO = "bpe4096-ctx128"


def gate(por_condicao, ancoras_ok=True):
    """por_condicao: nome -> (diffs, razoes_tempo_alvo|None por seed)."""
    pvals = {n: p_t_unilateral_menor_zero(d)
             for n, (d, _) in por_condicao.items() if n in PRIMARIOS}
    p_adj = holm(pvals) if pvals else {}
    res = {}
    for nome, (diffs, razoes) in por_condicao.items():
        if len(diffs) != 12:
            res[nome] = {"n": len(diffs), "veredito": "incompleto"}
            continue
        censurado = any(r is None for r in razoes)
        g = gate_bpe(diffs, [] if censurado else razoes)
        g["n"] = 12
        g["vitorias"] = sum(1 for d in diffs if d < 0)
        g["tempo_censurado"] = censurado
        if nome in p_adj:
            g["p_holm"] = round(p_adj[nome], 6)
        if nome == SECUNDARIO:
            g["veredito"] = "secundario"
        elif g["veredito"] == "avanca" and p_adj.get(nome, 1) >= 0.05:
            g["veredito"] = "inconclusivo"  # Holm barra
        for k in ("d_medio", "inf95", "sup95", "sd", "razao_tempo_alvo_geo"):
            if g.get(k) is not None:
                g[k] = round(g[k], 6)
        res[nome] = g
    if any(r["veredito"] == "incompleto" for r in res.values()) \
            or len(res) < len(PRIMARIOS) + 1:
        return {"veredito": "incompleto", "ancoras_ok": ancoras_ok,
                "condicoes": res}
    avancam = sorted((n for n in PRIMARIOS
                      if res[n]["veredito"] == "avanca"),
                     key=lambda n: res[n]["d_medio"])[:2]
    if avancam:
        ver = "finalistas"
    elif all(res[n]["veredito"] == "rejeita" for n in PRIMARIOS):
        ver = "rejeita_familia"
    else:
        ver = "sem_finalista"
    return {"veredito": ver, "finalistas": avancam,
            "ancoras_ok": ancoras_ok, "condicoes": res}


def main():
    # (grupo, seed) -> {condicao: resultado}
    jobs = {}
    for f in sorted(glob.glob("**/bpe_limpo.json", recursive=True)):
        d = json.loads(open(f).read())
        jobs[(d["grupo"], d["seed"])] = {x["condicao"]: x
                                         for x in d["resultados"]}
    # ancora byte256 identica entre grupos, por seed
    ancoras_ok = True
    for seed in sorted({s for _, s in jobs}):
        losses = [jobs[(g, seed)]["byte256"]["loss_byte_final"]
                  for g in ("g1", "g2", "g3") if (g, seed) in jobs
                  and "byte256" in jobs[(g, seed)]]
        if losses and max(losses) - min(losses) > 1e-4:
            ancoras_ok = False
    por_condicao = {}
    for nome in PRIMARIOS + [SECUNDARIO]:
        diffs, razoes = [], []
        for (grupo, seed), r in sorted(jobs.items()):
            if nome not in r or "byte256" not in r:
                continue
            diffs.append(r[nome]["loss_byte_final"]
                         - r["byte256"]["loss_byte_final"])
            t_b, t_byte = (r[nome]["tempo_ate_alvo_s"],
                           r["byte256"]["tempo_ate_alvo_s"])
            razoes.append(t_b / t_byte if t_b and t_byte else None)
        por_condicao[nome] = (diffs, razoes)
    out = gate(por_condicao, ancoras_ok)
    out["diffs"] = {n: [round(x, 4) for x in d]
                    for n, (d, _) in por_condicao.items()}
    out["jobs"] = len(jobs)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
