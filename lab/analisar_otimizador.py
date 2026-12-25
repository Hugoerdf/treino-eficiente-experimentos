"""Gate otimizador/LR/EMA: cada braco vs o PAI pareado (12 seeds).

Avanca se TODOS: finito 12/12 (erro/divergencia veta — e o ponto
do braco LR2), razao mediana tempo-ate-alvo <=0,90, razao mediana
tokens-ate-alvo <=0,95, >=8/12 vitorias de tempo, loss final
media nao pior que pai +0,005 (guarda de qualidade escondida).
Forte: tempo <=0,75. Rejeita: >=3 erros OU (mediana tempo >=1,0
E diff loss >=0). Resto: inconclusivo. Censurado no alvo: razao
penalizada = orcamento total do braco / ate-alvo do pai (limite
inferior honesto); pai censurado => par sem razao (precisa >=8
pares validos, senao incompleto).

Secundario registado, sem gate: COS_EMA vs EMA (o decay
acrescenta sobre a EMA, ou um dos dois chega?) e ganho EMA-vs-raw
dentro do mesmo treino (loss_raw_final - loss final dos bracos
EMA), que separa "EMA ajuda" de "schedule ajuda".
"""
import glob, json, statistics

PAI = {"COS": "BASE", "EMA": "BASE", "COS_EMA": "COS",
       "COS_EMA_LR2": "COS_EMA"}


def _razao(braco, pai, chave_alvo, chave_total):
    if not pai.get("alcancou"):
        return None
    if braco.get("alcancou"):
        return braco[chave_alvo] / pai[chave_alvo]
    return braco[chave_total] / pai[chave_alvo]


def par(braco, pai):
    """Par pareado; erro do braco conta, erro do pai invalida."""
    if "erro" in pai:
        return None
    if "erro" in braco:
        return {"erro_braco": True, "razao_tempo": None,
                "razao_tokens": None, "diff_loss": None}
    return {"erro_braco": False,
            "razao_tempo": _razao(braco, pai, "tempo_ate_alvo_s",
                                  "tempo_treino_s"),
            "razao_tokens": _razao(braco, pai, "tokens_ate_alvo",
                                   "tokens_total"),
            "diff_loss": braco["loss_validacao_final"]
            - pai["loss_validacao_final"]}


def gate_braco(pares):
    if len(pares) != 12 or any(p is None for p in pares):
        return {"n": len(pares), "veredito": "incompleto"}
    erros = sum(1 for p in pares if p["erro_braco"])
    validos = [p for p in pares if p["razao_tempo"] is not None]
    if len(validos) < 8:
        return {"n": 12, "erros": erros, "n_validos": len(validos),
                "veredito": "incompleto"}
    med_t = statistics.median(p["razao_tempo"] for p in validos)
    med_k = statistics.median(p["razao_tokens"] for p in validos)
    vitorias = sum(1 for p in validos if p["razao_tempo"] < 1.0)
    diffs = [p["diff_loss"] for p in pares if p["diff_loss"] is not None]
    diff_medio = statistics.mean(diffs) if diffs else None
    avanca = (erros == 0 and med_t <= 0.90 and med_k <= 0.95
              and vitorias >= 8 and diff_medio is not None
              and diff_medio <= 0.005)
    rejeita = erros >= 3 or (med_t >= 1.0 and diff_medio is not None
                             and diff_medio >= 0)
    return {"n": 12, "erros": erros, "n_validos": len(validos),
            "razao_mediana_tempo_alvo": round(med_t, 4),
            "razao_mediana_tokens_alvo": round(med_k, 4),
            "vitorias_tempo": vitorias,
            "diff_loss_final_medio": round(diff_medio, 6)
            if diff_medio is not None else None,
            "veredito": ("avanca_forte" if avanca and med_t <= 0.75
                         else "avanca" if avanca
                         else "rejeita" if rejeita else "inconclusivo")}


def gate(por_braco):
    res = {b: gate_braco(p) for b, p in por_braco.items()}
    if any(r["veredito"] == "incompleto" for r in res.values()):
        return {"veredito": "incompleto", "bracos": res}
    finalistas = [b for b in PAI
                  if res[b]["veredito"] in ("avanca", "avanca_forte")]
    return {"veredito": "finalistas" if finalistas else "sem_finalista",
            "finalistas": finalistas, "bracos": res,
            "nota": "finalista vai a confirmacao na receita 50M "
                    "(Kaggle) antes de entrar; instrumento 21,4M "
                    "nao prova a prova de 5h"}


def main():
    por_seed = {}
    for f in sorted(glob.glob("**/otimizador.json", recursive=True)):
        d = json.loads(open(f).read())
        por_seed[d["seed"]] = {x["condicao"]: x for x in d["resultados"]}
    por_braco = {}
    for braco, pai in PAI.items():
        por_braco[braco] = [par(por_seed[s][braco], por_seed[s][pai])
                            for s in sorted(por_seed)
                            if braco in por_seed[s] and pai in por_seed[s]]
    out = gate(por_braco)
    # secundarios: decay sobre EMA; EMA vs raw no mesmo treino
    if all("COS_EMA" in por_seed[s] and "EMA" in por_seed[s]
           for s in por_seed) and len(por_seed) == 12:
        out["secundario_cos_ema_vs_ema"] = gate_braco(
            [par(por_seed[s]["COS_EMA"], por_seed[s]["EMA"])
             for s in sorted(por_seed)])
    ganhos = {}
    for braco in ("EMA", "COS_EMA", "COS_EMA_LR2"):
        vals = [por_seed[s][braco]["loss_raw_final"]
                - por_seed[s][braco]["loss_validacao_final"]
                for s in sorted(por_seed)
                if "erro" not in por_seed[s].get(braco, {})]
        if vals:
            ganhos[braco] = {"ema_vs_raw_medio": round(
                statistics.mean(vals), 6), "n": len(vals)}
    out["ema_vs_raw"] = ganhos
    print(json.dumps(out))


if __name__ == "__main__":
    main()
