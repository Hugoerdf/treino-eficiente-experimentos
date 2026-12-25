"""Gates fortes B4 confirmacao 50M. Primario B4_SQRT vs B8.

Promove B4 (batch4+regra sqrt) para a receita se TUDO:
- 12/12 pares validos, zero erros nos dois bracos primarios;
- ambos alcancam o alvo em >=10/12 seeds;
- razao mediana tempo-ate-alvo <= 0,85 e >=10/12 vitorias;
- sup95 unilateral do log(razao tempo) < 0;
- razao mediana tokens-ate-alvo <= 0,90 (ganho de dados real,
  nao so relogio);
- loss final media B4_SQRT <= B8 + 0,005 nats/byte.
Sinal: mediana tempo <=0,95 e >=8/12 sem fechar o forte.
Rejeita: mediana tempo >=1,0 ou <=4/12 vitorias.
B4_LR4 e diagnostico reportado, nunca promove sozinho.
Censura: par sem alvo nos dois nao entra nas razoes; alvo so num
braco conta vitoria/derrota conforme o lado, sem razao inventada.
"""
import glob, json, math, statistics

SEEDS = list(range(5700, 5712))


def _sup95_log(razoes):
    logs = [math.log(r) for r in razoes]
    n = len(logs)
    if n < 2:
        return None
    media = sum(logs) / n
    sd = math.sqrt(sum((x - media) ** 2 for x in logs) / (n - 1))
    t95 = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return media + t95 * sd / math.sqrt(n)


def comparar(pares, braco):
    """pares: {seed: {condicao: resultado}}."""
    razoes_t, razoes_tok, vitorias, alc_b, alc_c = [], [], 0, 0, 0
    diffs, erros, validos = [], 0, 0
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get("B8"), r.get(braco)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        validos += 1
        diffs.append(c["loss_byte_final"] - b["loss_byte_final"])
        alc_b += bool(b["alcancou"])
        alc_c += bool(c["alcancou"])
        if b["alcancou"] and c["alcancou"]:
            razoes_t.append(c["tempo_ate_alvo_s"]
                            / b["tempo_ate_alvo_s"])
            razoes_tok.append(c["tokens_ate_alvo"]
                              / b["tokens_ate_alvo"])
            vitorias += c["tempo_ate_alvo_s"] < b["tempo_ate_alvo_s"]
        elif c["alcancou"]:
            vitorias += 1
    med_t = statistics.median(razoes_t) if razoes_t else None
    med_tok = statistics.median(razoes_tok) if razoes_tok else None
    sup = _sup95_log(razoes_t) if razoes_t else None
    diff = sum(diffs) / len(diffs) if diffs else None
    return {"braco": braco, "validos": validos, "erros": erros,
            "alcancou_b8": alc_b, "alcancou_braco": alc_c,
            "razao_tempo_mediana": med_t,
            "razao_tokens_mediana": med_tok,
            "vitorias": vitorias, "sup95_log_tempo": sup,
            "diff_loss_final_medio": diff}


def veredito(comp):
    forte = (comp["validos"] == 12 and comp["erros"] == 0
             and comp["alcancou_b8"] >= 10
             and comp["alcancou_braco"] >= 10
             and comp["razao_tempo_mediana"] is not None
             and comp["razao_tempo_mediana"] <= 0.85
             and comp["vitorias"] >= 10
             and comp["sup95_log_tempo"] is not None
             and comp["sup95_log_tempo"] < 0
             and comp["razao_tokens_mediana"] is not None
             and comp["razao_tokens_mediana"] <= 0.90
             and comp["diff_loss_final_medio"] is not None
             and comp["diff_loss_final_medio"] <= 0.005)
    if forte:
        return "promove_b4_receita"
    med = comp["razao_tempo_mediana"]
    if med is not None and med <= 0.95 and comp["vitorias"] >= 8:
        return "sinal_b4_sem_promocao"
    if med is not None and (med >= 1.0 or comp["vitorias"] <= 4):
        return "rejeita_b4_na_receita"
    return "inconclusivo"


def main():
    pares = {}
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "B4-CONFIRMACAO-50M":
            continue
        pares[d["seed"]] = {r["condicao"]: r
                            for r in d["resultados"]}
    primario = comparar(pares, "B4_SQRT")
    diagnostico = comparar(pares, "B4_LR4")
    print(json.dumps({"primario": primario,
                      "veredito": veredito(primario),
                      "diagnostico_b4_lr4": diagnostico},
                     indent=1))


if __name__ == "__main__":
    main()
