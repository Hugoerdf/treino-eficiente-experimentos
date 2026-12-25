"""Gates teorias lote 1 (relatorio teorias-novas 2026-12-25).

Gate comum avancar: diff loss <= -0,010 vs pai pareado, >=8/12
vitorias, tempo/token <= 1,10x. Matar: diff >= +0,005 ou
tempo > 1,25x sem ganho.
T02 (L1/L2 vs BASE): gate comum; loss de validacao e SEM repeso
(anti-maquiagem embutido). Tempo do BASE corrigido do custo da
media T01 (tempo_sem_media_s).
T01 (SWA/EMA995 vs raw, mesmo treino): especifico — avanca se
diff <= -0,005 e >=9/12 vitorias; overhead da media registado.
T04 (MOE_AUXFREE vs MOE_AUX): gate comum + carga max/min da pior
camada < 1,5 e overflow medio < 5%. Sinal (nao avanca): diff
<= -0,005, >=8/12 e balanceamento ok — reformular, nao empilhar.
"""
import glob, json, statistics

PAI = {"T02_L1": "BASE", "T02_L2": "BASE", "MOE_AUXFREE": "MOE_AUX"}


def _tempo(r):
    return r.get("tempo_sem_media_s", r["tempo_treino_s"])


def gate_comum(pares):
    """pares: [(diff_loss, razao_tempo)] por seed."""
    if len(pares) != 12:
        return {"n": len(pares), "veredito": "incompleto"}
    diffs = [d for d, _ in pares]
    diff_medio = statistics.mean(diffs)
    vitorias = sum(1 for d in diffs if d < 0)
    razao_tempo = statistics.median(r for _, r in pares)
    base = {"n": 12, "diff_medio": round(diff_medio, 6),
            "vitorias": vitorias,
            "razao_tempo_mediana": round(razao_tempo, 4)}
    if diff_medio >= 0.005 or (razao_tempo > 1.25 and diff_medio > -0.010):
        return {**base, "veredito": "morre"}
    if diff_medio <= -0.010 and vitorias >= 8 and razao_tempo <= 1.10:
        return {**base, "veredito": "avanca"}
    if diff_medio <= -0.005 and vitorias >= 8 and razao_tempo <= 1.10:
        return {**base, "veredito": "sinal"}
    return {**base, "veredito": "nao_avanca"}


def gate_t01(diffs, overheads):
    if len(diffs) != 12:
        return {"n": len(diffs), "veredito": "incompleto"}
    diff_medio = statistics.mean(diffs)
    vitorias = sum(1 for d in diffs if d < 0)
    base = {"n": 12, "diff_medio": round(diff_medio, 6),
            "vitorias": vitorias,
            "overhead_media_mediano": round(
                statistics.median(overheads), 4)}
    if diff_medio >= 0.005:
        return {**base, "veredito": "morre"}
    if diff_medio <= -0.005 and vitorias >= 9:
        return {**base, "veredito": "avanca"}
    if diff_medio < 0 and vitorias >= 8:
        return {**base, "veredito": "sinal"}
    return {**base, "veredito": "nao_avanca"}


def gate_t04(pares, cargas_max_min, overflows):
    g = gate_comum(pares)
    if g["veredito"] == "incompleto":
        return g
    carga_med = statistics.median(cargas_max_min)
    overflow_med = statistics.median(overflows)
    g["carga_max_min_mediana"] = round(carga_med, 3)
    g["overflow_medio_mediano"] = round(overflow_med, 4)
    balanceado = carga_med < 1.5 and overflow_med < 0.05
    g["balanceado"] = balanceado
    if g["veredito"] in ("avanca", "sinal") and not balanceado:
        g["veredito"] = "nao_avanca_desbalanceado"
    return g


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/teorias-lote1.json", recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x for x in d["resultados"]}
    out = {"bracos": {}}
    for braco, pai in PAI.items():
        pares, cargas, overflows = [], [], []
        for seed in sorted(por_seed):
            r = por_seed[seed]
            if "erro" in r.get(braco, {}) or "erro" in r.get(pai, {}):
                continue
            pares.append((
                r[braco]["loss_validacao_final"]
                - r[pai]["loss_validacao_final"],
                _tempo(r[braco]) / _tempo(r[pai])))
            if braco == "MOE_AUXFREE":
                cargas.append(
                    r[braco]["t04"]["carga_max_min_pior_camada"])
                overflows.append(r[braco]["t04"]["overflow_medio"])
        out["bracos"][braco] = (
            gate_t04(pares, cargas, overflows)
            if braco == "MOE_AUXFREE" else gate_comum(pares))
        out["bracos"][braco]["diffs"] = [round(d, 4) for d, _ in pares]
    for nome, chave in (("T01_SWA", "loss_swa_final"),
                        ("T01_EMA995", "loss_ema995_final")):
        diffs, overheads = [], []
        for seed in sorted(por_seed):
            r = por_seed[seed].get("BASE", {})
            if "erro" in r or "t01" not in r:
                continue
            diffs.append(r["t01"][chave] - r["t01"]["loss_raw_final"])
            overheads.append(r["t01"]["overhead_media_razao"])
        out["bracos"][nome] = gate_t01(diffs, overheads)
        out["bracos"][nome]["diffs"] = [round(d, 4) for d in diffs]
    avancam = [b for b, g in out["bracos"].items()
               if g["veredito"] == "avanca"]
    if any(g["veredito"] == "incompleto"
           for g in out["bracos"].values()):
        out["veredito"] = "incompleto"
    else:
        out["veredito"] = "finalistas" if avancam else "sem_finalista"
    out["finalistas"] = avancam
    print(json.dumps(out))


if __name__ == "__main__":
    main()
