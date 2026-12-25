"""Gates sweep vocab >8192 iso-params/iso-bytes vs BPE8192_ISO.

Cada candidato 12288/16384/24576 comparado pareado (mesmo job/seed)
com a baseline. Alvo primario loss/byte<=1,80.

Promove candidato a nova baseline so com TUDO:
- 12/12 pares validos, zero erros;
- diff loss final medio <= -0,010 e >=9/12 vitorias de loss;
- tempo-ate-alvo: razao mediana (ou limite superior rigoroso sob
  censura da baseline) <=0,95, >=9/12 vitorias de tempo, e
  sup95 unilateral log(razao/limite) <0;
- bytes-ate-alvo: razao/limite mediano <=0,97;
- candidato alcanca alvo >=10/12;
- sem censura esquerda em >2 pares (razao inicial nao e exata);
- params dentro de 0,05% da baseline (assertado no preflight e
  re-verificado aqui a partir dos resultados).
Censura rigorosa: candidato alcanca e baseline nao => vitoria e
razao verdadeira < tempo_candidato/tempo_total_baseline (limite
superior, nunca igualdade inventada); bytes analogamente com
bytes_total da baseline. Baseline alcanca e candidato nao =>
derrota, sem razao. Nenhum alcanca => sem vitoria nem razao.
Sinal: diff<=-0,005 e tempo<=1,0 sem fechar forte.
Rejeita: diff>=0 ou tempo>=1,05 ou alcanca <= baseline-3.
Familia: se >1 promove, vencedor e menor razao/limite mediano de
tempo; os outros ficam registados, nao empilham claim.
Determinismo: divergencia_reavaliacao>1e-4 marca false.
"""
import glob, json, math, statistics

SEEDS = list(range(5900, 5912))
BASE = "BPE8192_ISO"
CANDIDATOS = ["BPE12288_ISO", "BPE16384_ISO", "BPE24576_ISO"]
PARAMS_BASE = 54_590_081


def _sup95_log(razoes):
    logs = [math.log(r) for r in razoes if r and r > 0]
    n = len(logs)
    if n < 2:
        return None
    media = sum(logs) / n
    sd = math.sqrt(sum((x - media) ** 2 for x in logs) / (n - 1))
    t95 = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return media + t95 * sd / math.sqrt(n)


def comparar(pares, braco):
    razoes_t, razoes_b, razoes_tok = [], [], []
    limites_t, limites_b = [], []
    vitorias_t = vitorias_loss = 0
    alc_c = alc_b = validos = erros = censura_esq = 0
    diffs, params = [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(BASE), r.get(braco)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        validos += 1
        params.append(c.get("params"))
        diffs.append(c["loss_byte_final"] - b["loss_byte_final"])
        vitorias_loss += c["loss_byte_final"] < b["loss_byte_final"]
        alc_b += bool(b["alcancou"])
        alc_c += bool(c["alcancou"])
        if b.get("censura_esquerda") or c.get("censura_esquerda"):
            censura_esq += 1
            continue
        if b["alcancou"] and c["alcancou"]:
            rt = c["tempo_ate_alvo_s"] / b["tempo_ate_alvo_s"]
            rb = c["bytes_ate_alvo"] / b["bytes_ate_alvo"]
            razoes_t.append(rt); limites_t.append(rt)
            razoes_b.append(rb); limites_b.append(rb)
            razoes_tok.append(c["tokens_ate_alvo"]
                              / b["tokens_ate_alvo"])
            vitorias_t += c["tempo_ate_alvo_s"] < b["tempo_ate_alvo_s"]
        elif c["alcancou"] and not b["alcancou"]:
            # limite superior rigoroso da razao verdadeira
            limites_t.append(c["tempo_ate_alvo_s"] / b["tempo_treino_s"])
            limites_b.append(c["bytes_ate_alvo"] / b["bytes_total"])
            vitorias_t += 1
    med = lambda xs: statistics.median(xs) if xs else None
    return {"braco": braco, "validos": validos, "erros": erros,
            "alcancou_baseline": alc_b, "alcancou_braco": alc_c,
            "censura_esquerda_pares": censura_esq,
            "razao_tempo_mediana_exata": med(razoes_t),
            "limite_tempo_mediano": med(limites_t),
            "n_razoes_tempo": len(limites_t),
            "razao_bytes_mediana_exata": med(razoes_b),
            "limite_bytes_mediano": med(limites_b),
            "razao_tokens_mediana_exata": med(razoes_tok),
            "vitorias_tempo": vitorias_t,
            "vitorias_loss": vitorias_loss,
            "sup95_log_limite_tempo": _sup95_log(limites_t),
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "params": params[0] if params else None,
            "params_desvio_frac": (
                abs(params[0] - PARAMS_BASE) / PARAMS_BASE
                if params and params[0] else None)}


def veredito_candidato(c):
    forte = (c["validos"] == 12 and c["erros"] == 0
             and c["alcancou_braco"] >= 10
             and c["censura_esquerda_pares"] <= 2
             and c["n_razoes_tempo"] >= 10
             and c["limite_tempo_mediano"] is not None
             and c["limite_tempo_mediano"] <= 0.95
             and c["vitorias_tempo"] >= 9
             and c["sup95_log_limite_tempo"] is not None
             and c["sup95_log_limite_tempo"] < 0
             and c["limite_bytes_mediano"] is not None
             and c["limite_bytes_mediano"] <= 0.97
             and c["diff_loss_final_medio"] is not None
             and c["diff_loss_final_medio"] <= -0.010
             and c["vitorias_loss"] >= 9
             and c["params_desvio_frac"] is not None
             and c["params_desvio_frac"] <= 0.0005)
    if forte:
        return "promove_nova_baseline"
    med, diff = c["limite_tempo_mediano"], c["diff_loss_final_medio"]
    if med is not None and diff is not None and med <= 1.0 \
            and diff <= -0.005:
        return "sinal_sem_promocao"
    if (diff is not None and diff >= 0) \
            or (med is not None and med >= 1.05) \
            or c["alcancou_braco"] <= c["alcancou_baseline"] - 3:
        return "rejeita_na_receita"
    return "inconclusivo"


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "VOCAB-ACIMA-8192-ISO":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    comparacoes = {b: comparar(pares, b) for b in CANDIDATOS}
    vereditos = {b: veredito_candidato(c)
                 for b, c in comparacoes.items()}
    promovidos = [b for b, v in vereditos.items()
                  if v == "promove_nova_baseline"]
    vencedor = min(promovidos,
                   key=lambda b: comparacoes[b]["limite_tempo_mediano"],
                   default=None)
    geral = (f"promove_{vencedor}" if vencedor else
             "sinal_sem_promocao" if "sinal_sem_promocao"
             in vereditos.values() else
             "rejeita_todos" if all(v == "rejeita_na_receita"
                                    for v in vereditos.values())
             else "inconclusivo")
    print(json.dumps({"comparacoes": comparacoes,
                      "vereditos": vereditos,
                      "veredito_geral": geral,
                      "vencedor": vencedor,
                      "determinismo_ok": determinismo_ok,
                      "divergencia_reavaliacao_max": div_max},
                     indent=1))


if __name__ == "__main__":
    main()
