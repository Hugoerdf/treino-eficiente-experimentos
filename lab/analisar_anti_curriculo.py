"""Gate anti-curriculo: ANTI-DIF vs YOKE, diff loss final pareada."""
import glob, json, math, statistics, sys

def gate(diffs):
    n = len(diffs)
    if n != 12:
        return {"n": n, "veredito": "incompleto"}
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    sup95 = m + 1.7959 * sd / math.sqrt(n)  # t unilateral df=11
    v = sum(1 for d in diffs if d < 0)
    if m <= -0.010 and sup95 < 0 and v >= 9:
        ver = "promove_anti_dif"
    elif m >= -0.005:
        ver = "nao_promove"
    else:
        ver = "inconclusivo"
    return {"n": n, "diff_medio": round(m, 6), "sup95": round(sup95, 6),
            "vitorias": v, "veredito": ver}

def main():
    diffs = []
    for f in sorted(glob.glob("**/anti_curriculo.json", recursive=True)):
        d = json.loads(open(f).read())
        r = {x["condicao"]: x for x in d["resultados"]}
        if "erro" in r.get("ANTI-DIF", {}) or "erro" in r.get("YOKE", {}):
            continue
        diffs.append(r["ANTI-DIF"]["loss_validacao_final"]
                     - r["YOKE"]["loss_validacao_final"])
    print(json.dumps({**gate(diffs), "diffs": [round(x,4) for x in diffs]}))

if __name__ == "__main__":
    main()
