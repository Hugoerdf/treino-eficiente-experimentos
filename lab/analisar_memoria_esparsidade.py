"""Gates screening LEE (pre-registados; nao alterar apos ver dados).

Elegivel (LEE-TOP4/TOP8) avanca no maximo 1, por uma via:
  QUALIDADE: diff final medio <=-0,010 vs BASE, >=8/12 vitorias,
    sup95 pareado <0, tempo medio <=1,05x BASE (o MoE top2 morreu
    a 1,056x: aqui o teto e mais apertado), diff vs PLACEBO
    <=-0,005 (conteudo, nao params/compute extra) e diff vs
    DENSA <=+0,003 (esparsidade nao perde p/ leitura densa).
  EFICIENCIA: loss guarda diff <=+0,005 vs BASE, tempo-ate-
    qualidade medio <=0,90x BASE (passos interpolados da curva
    ate a loss final do BASE da mesma seed; tempo proporcional),
    e diff vs PLACEBO <=-0,005.
Guarda em ambas: pior seed diff <=+0,06 (sem seed catastrofica).
Melhor diff elegivel >-0,005 sem via eficiencia = rejeita a
familia. Avancar = so confirmacao longa (licao EPN), nunca
promocao direta.
"""
import glob, json, math, statistics

CONTROLO = "BASE"
ELEGIVEIS = ["LEE-TOP4", "LEE-TOP8"]
PASSOS, BATCH, CTX = 600, 8, 128
T95_11 = 1.796  # t unilateral 95%, 11 gl


def passos_ate(curva, alvo):
    """Passos (interpolados) ate a curva atingir `alvo`; None se nunca."""
    pontos = sorted((int(p), v) for p, v in curva.items())
    if pontos[0][1] <= alvo:
        return float(pontos[0][0])
    for (p0, v0), (p1, v1) in zip(pontos, pontos[1:]):
        if v1 <= alvo:
            if v0 == v1:
                return float(p1)
            return p0 + (p1 - p0) * (v0 - alvo) / (v0 - v1)
    return None


def _stats(diffs):
    n = len(diffs)
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    return {"n": n, "diff_medio": round(m, 6),
            "vitorias": sum(1 for d in diffs if d < 0),
            "sup95": round(m + T95_11 * sd / math.sqrt(n), 6),
            "pior_seed": round(max(diffs), 6)}


def gate_arm(pares):
    """pares: lista de dicts por seed com diffs/razoes ja pareados."""
    if len(pares) != 12:
        return {"n": len(pares), "veredito": "incompleto"}
    base = _stats([p["diff_base"] for p in pares])
    placebo = _stats([p["diff_placebo"] for p in pares])
    densa = _stats([p["diff_densa"] for p in pares])
    tempo = statistics.mean(p["tempo_razao"] for p in pares)
    taq = [p["tempo_ate_razao"] for p in pares
           if p["tempo_ate_razao"] is not None]
    tempo_ate = statistics.mean(taq) if len(taq) == 12 else None
    guarda = base["pior_seed"] <= 0.06
    qualidade = (base["diff_medio"] <= -0.010
                 and base["vitorias"] >= 8 and base["sup95"] < 0
                 and tempo <= 1.05
                 and placebo["diff_medio"] <= -0.005
                 and densa["diff_medio"] <= 0.003 and guarda)
    eficiencia = (base["diff_medio"] <= 0.005
                  and tempo_ate is not None and tempo_ate <= 0.90
                  and placebo["diff_medio"] <= -0.005 and guarda)
    return {"vs_base": base, "vs_placebo": placebo, "vs_densa": densa,
            "tempo_razao": round(tempo, 4),
            "tempo_ate_qualidade_razao":
                round(tempo_ate, 4) if tempo_ate is not None else None,
            "tokens_ate_qualidade_medio":
                round(statistics.mean(p["passos_ate"] for p in pares)
                      * BATCH * CTX) if len(taq) == 12 else None,
            "via": ("qualidade" if qualidade else
                    "eficiencia" if eficiencia else None),
            "veredito": "avanca" if (qualidade or eficiencia)
            else "nao_avanca"}


def gate(por_braco):
    res = {b: gate_arm(p) for b, p in por_braco.items()}
    if any(r["veredito"] == "incompleto" for r in res.values()):
        return {"veredito": "incompleto", "bracos": res}
    avancam = sorted((b for b in ELEGIVEIS
                      if res[b]["veredito"] == "avanca"),
                     key=lambda b: res[b]["vs_base"]["diff_medio"])[:1]
    melhor = min(res[b]["vs_base"]["diff_medio"] for b in ELEGIVEIS)
    if avancam:
        ver = "finalista_confirmacao_longa"
    elif melhor > -0.005:
        ver = "rejeita_familia"
    else:
        ver = "sem_finalista"
    return {"veredito": ver, "finalistas": avancam, "bracos": res}


def pares_de(por_seed, braco):
    pares = []
    for seed in sorted(por_seed):
        r = por_seed[seed]
        if any("erro" in r.get(b, {}) or b not in r
               for b in [braco, CONTROLO, "LEE-PLACEBO", "LEE-DENSA"]):
            continue
        alvo = r[CONTROLO]["loss_validacao_final"]
        passos = passos_ate(r[braco]["curva"], alvo)
        pares.append({
            "diff_base": r[braco]["loss_validacao_final"] - alvo,
            "diff_placebo": r[braco]["loss_validacao_final"]
                            - r["LEE-PLACEBO"]["loss_validacao_final"],
            "diff_densa": r[braco]["loss_validacao_final"]
                          - r["LEE-DENSA"]["loss_validacao_final"],
            "tempo_razao": r[braco]["tempo_s"]
                           / r[CONTROLO]["tempo_s"],
            "passos_ate": passos,
            "tempo_ate_razao": (r[braco]["tempo_s"] * passos / PASSOS)
                               / r[CONTROLO]["tempo_s"]
                               if passos is not None else None})
    return pares


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/memoria_esparsidade.json",
                              recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x
                               for x in d["resultados"]}
    print(json.dumps(gate({b: pares_de(por_seed, b)
                           for b in ELEGIVEIS}), indent=1))


if __name__ == "__main__":
    main()
