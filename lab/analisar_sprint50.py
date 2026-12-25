"""Gate sprint 50M qualidade-tempo: cada braco vs o PAI pareado.

Avanca: razao mediana tempo-ate-alvo <=0,90 E >=8/12 vitorias de
tempo E loss final media nao pior que pai +0,005. Forte: <=0,75.
Censurado (nao alcancou alvo): razao penalizada usa orcamento
total do braco / tempo-ate-alvo do pai (limite inferior honesto);
se o pai tambem censurou, o par nao conta para razao/vitoria.
Produto das razoes medianas da escada DENSO->NGPT->NGPT_MTP->
(+SCRATCH) estima ganho acumulado rumo aos 2,45x (declarado
extrapolacao de instrumento 21,4M, nao prova 50M).
"""
import glob, json, statistics

PAI = {"NGPT": "DENSO", "NGPT_MTP": "NGPT",
       "NGPT_MTP_SCRATCH": "NGPT_MTP", "MOE_TOP2": "DENSO"}
ESCADA = ["NGPT", "NGPT_MTP", "NGPT_MTP_SCRATCH"]


def razao_par(braco, pai):
    """Razao tempo-ate-alvo braco/pai; None se pai censurado."""
    if not pai.get("alcancou"):
        return None
    if braco.get("alcancou"):
        return braco["tempo_ate_alvo_s"] / pai["tempo_ate_alvo_s"]
    return braco["tempo_treino_s"] / pai["tempo_ate_alvo_s"]


def gate_braco(pares):
    """pares: [(razao_ou_None, diff_loss_final)] por seed."""
    validos = [(r, d) for r, d in pares if r is not None]
    if len(pares) != 12 or len(validos) < 8:
        return {"n": len(pares), "n_validos": len(validos),
                "veredito": "incompleto"}
    razoes = [r for r, _ in validos]
    mediana = statistics.median(razoes)
    vitorias = sum(1 for r in razoes if r < 1.0)
    diff_medio = statistics.mean(d for _, d in pares)
    avanca = mediana <= 0.90 and vitorias >= 8 and diff_medio <= 0.005
    return {"n": len(pares), "n_validos": len(validos),
            "razao_mediana_tempo_alvo": round(mediana, 4),
            "vitorias_tempo": vitorias,
            "diff_loss_final_medio": round(diff_medio, 6),
            "veredito": ("avanca_forte" if avanca and mediana <= 0.75
                         else "avanca" if avanca else "nao_avanca")}


def gate(por_braco):
    res = {b: gate_braco(p) for b, p in por_braco.items()}
    if any(r["veredito"] == "incompleto" for r in res.values()):
        return {"veredito": "incompleto", "bracos": res}
    produto = 1.0
    for b in ESCADA:
        produto *= res[b]["razao_mediana_tempo_alvo"]
    avancam = [b for b in PAI if res[b]["veredito"] != "nao_avanca"]
    return {"veredito": "finalistas" if avancam else "sem_finalista",
            "finalistas": avancam, "bracos": res,
            "produto_escada_razao": round(produto, 4),
            "ganho_escada_estimado_x": round(1 / produto, 3)
            if produto > 0 else None,
            "nota": "ganho de instrumento 21,4M; prova 50M/5h "
                    "precisa 2,45x a 50M com qualidade igual/melhor"}


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/sprint50.json", recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x for x in d["resultados"]}
    por_braco = {}
    for braco, pai in PAI.items():
        pares = []
        for seed in sorted(por_seed):
            r = por_seed[seed]
            if "erro" in r.get(braco, {}) or "erro" in r.get(pai, {}):
                continue
            pares.append((razao_par(r[braco], r[pai]),
                          r[braco]["loss_validacao_final"]
                          - r[pai]["loss_validacao_final"]))
        por_braco[braco] = pares
    out = gate(por_braco)
    out["razoes"] = {b: [round(r, 4) if r is not None else None
                         for r, _ in p] for b, p in por_braco.items()}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
