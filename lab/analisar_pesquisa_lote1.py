"""Gate pesquisa lote 1: ET vs MOE_TOP2, Hyperball vs DENSO.

Avanca: diff loss final medio <= -0,010 E >=8/12 vitorias E
razao mediana de tempo <=1,10. ET extra: esp/token medio em
[1,6;2,4], overflow medio <0,05, utilizacao media de cada
especialista >=0,025 (5% do alvo 0,5; sem morto). Hyperball:
maximo 1 eta avanca (menor diff); desvio de norma reportado.
Incompleto se faltar seed/braco ou houver erro.
"""
import glob, json, statistics

PAI = {"HYPERBALL_002": "DENSO", "HYPERBALL_005": "DENSO",
       "MOE_ET": "MOE_TOP2"}


def gate_braco(pares, extra_ok=True):
    """pares: [(diff_loss, razao_tempo)] por seed."""
    if len(pares) != 12:
        return {"n": len(pares), "veredito": "incompleto"}
    diffs = [d for d, _ in pares]
    diff_medio = statistics.mean(diffs)
    vitorias = sum(1 for d in diffs if d < 0)
    razao = statistics.median(r for _, r in pares)
    avanca = (diff_medio <= -0.010 and vitorias >= 8
              and razao <= 1.10 and extra_ok)
    return {"n": 12, "diff_loss_medio": round(diff_medio, 6),
            "vitorias": vitorias,
            "razao_tempo_mediana": round(razao, 4),
            "extra_ok": extra_ok,
            "veredito": "avanca" if avanca else "nao_avanca"}


def gate(por_braco, et_stats=None):
    res = {}
    for braco, pares in por_braco.items():
        extra = True
        if braco == "MOE_ET":
            if not et_stats:
                extra = False
            else:
                extra = (1.6 <= et_stats["esp_por_token_medio"] <= 2.4
                         and et_stats["overflow_medio"] < 0.05
                         and min(et_stats["util_media"]) >= 0.025)
        res[braco] = gate_braco(pares, extra)
    if any(r["veredito"] == "incompleto" for r in res.values()):
        return {"veredito": "incompleto", "bracos": res}
    hb = [b for b in ("HYPERBALL_002", "HYPERBALL_005")
          if res[b]["veredito"] == "avanca"]
    if len(hb) > 1:
        vencedor = min(hb, key=lambda b: res[b]["diff_loss_medio"])
        for b in hb:
            if b != vencedor:
                res[b]["veredito"] = "nao_avanca_max1_eta"
    finalistas = [b for b in PAI if res[b]["veredito"] == "avanca"]
    return {"veredito": "finalistas" if finalistas else "sem_finalista",
            "finalistas": finalistas, "bracos": res,
            "et_stats": et_stats,
            "nota": "screening 21,4M CPU; finalista confirma a "
                    "50M/Kaggle antes de entrar na pilha"}


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/pesquisa-lote1.json",
                              recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x
                               for x in d["resultados"]}
    por_braco = {}
    for braco, pai in PAI.items():
        pares = []
        for seed in sorted(por_seed):
            r = por_seed[seed]
            if "erro" in r.get(braco, {}) or "erro" in r.get(pai, {}):
                continue
            pares.append(
                (r[braco]["loss_validacao_final"]
                 - r[pai]["loss_validacao_final"],
                 r[braco]["tempo_treino_s"] / r[pai]["tempo_treino_s"]))
        por_braco[braco] = pares
    ets = [por_seed[s]["MOE_ET"]["et"] for s in sorted(por_seed)
           if "et" in por_seed[s].get("MOE_ET", {})]
    et_stats = None
    if ets:
        et_stats = {
            "esp_por_token_medio": round(statistics.mean(
                e["esp_por_token_medio"] for e in ets), 3),
            "overflow_medio": round(statistics.mean(
                e["overflow_medio"] for e in ets), 4),
            "util_media": [round(statistics.mean(
                e["util_media"][i] for e in ets), 4)
                for i in range(len(ets[0]["util_media"]))]}
    out = gate(por_braco, et_stats)
    out["diffs"] = {b: [round(d, 4) for d, _ in p]
                    for b, p in por_braco.items()}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
