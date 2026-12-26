"""Gates vocabulario alem de 32768.

Candidatos V49152/V65536/V98304 vs base V32768, pareados mesmo
job/seed, alvo primario loss/byte<=1,70. Geometria encolhe com
vocab (iso-params ~54,59M, iso-bytes ~130,82/seq): a pergunta
e se a fronteira vocab continua a pagar o encolhimento.
65536 usa merges singleton alem do suporte >=2 (52600) e
98304 tem linhas mortas (suporte maximo 80391) — declarado.

Promove so com tudo: 12/12 validos, zero erros, base e candidato
alcancam >=10/12, censura esquerda <=2, >=10 razoes exatas,
tempo mediano <=0,90, >=10/12 vitorias tempo, sup95(log)<0,
bytes mediano <=0,92, diff loss <=-0,010, >=9/12 vitorias loss,
params <=0,2% do alvo. Censura: candidato alcanca/base nao =
vitoria + limite superior registado, nunca razao inventada nem
promocao so por censura. Sinal: limite tempo <=0,97 e
diff<=-0,005 sem fechar forte. Rejeita: diff>=0, tempo>=1,0 ou
alcanca <=base-3. Vencedor = promovido de menor tempo mediano;
sem promovidos, 32768 continua o teto medido. Adjacentes
registados para ler onde a fronteira quebra.
Determinismo: divergencia>1e-4 marca false.
"""
import glob, json, math, statistics

SEEDS = list(range(7300, 7312))
BASE = "V32768"
CANDIDATOS = ["V49152", "V65536", "V98304"]
ADJACENTES = [("V32768", "V49152"), ("V49152", "V65536"),
              ("V65536", "V98304")]
PARAMS_ALVO = 54_590_081


def _sup95_log(razoes):
    logs = [math.log(r) for r in razoes if r and r > 0]
    n = len(logs)
    if n < 2:
        return None
    media = sum(logs) / n
    sd = math.sqrt(sum((x - media) ** 2 for x in logs) / (n - 1))
    t95 = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return media + t95 * sd / math.sqrt(n)


def comparar(pares, base, braco):
    razoes_t, razoes_b, razoes_tok = [], [], []
    limites_t, limites_b = [], []
    vitorias_t = vitorias_loss = 0
    alc_c = alc_b = validos = erros = censura_esq = 0
    diffs, params = [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(base), r.get(braco)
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
            limites_t.append(c["tempo_ate_alvo_s"] / b["tempo_treino_s"])
            limites_b.append(c["bytes_ate_alvo"] / b["bytes_total"])
            vitorias_t += 1
    med = lambda xs: statistics.median(xs) if xs else None
    return {"braco": braco, "base": base,
            "validos": validos, "erros": erros,
            "alcancou_baseline": alc_b, "alcancou_braco": alc_c,
            "censura_esquerda_pares": censura_esq,
            "razao_tempo_mediana_exata": med(razoes_t),
            "n_razoes_tempo_exatas": len(razoes_t),
            "limite_tempo_mediano": med(limites_t),
            "n_limites_tempo": len(limites_t),
            "razao_bytes_mediana_exata": med(razoes_b),
            "limite_bytes_mediano": med(limites_b),
            "razao_tokens_mediana_exata": med(razoes_tok),
            "vitorias_tempo": vitorias_t,
            "vitorias_loss": vitorias_loss,
            "sup95_log_tempo_exato": _sup95_log(razoes_t),
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "params": params[0] if params else None,
            "params_desvio_frac": (
                abs(params[0] - PARAMS_ALVO) / PARAMS_ALVO
                if params and params[0] else None)}


def veredito_candidato(c):
    forte = (c["validos"] == 12 and c["erros"] == 0
             and c["alcancou_braco"] >= 10
             and c["alcancou_baseline"] >= 10
             and c["censura_esquerda_pares"] <= 2
             and c["n_razoes_tempo_exatas"] >= 10
             and c["razao_tempo_mediana_exata"] is not None
             and c["razao_tempo_mediana_exata"] <= 0.90
             and c["vitorias_tempo"] >= 10
             and c["sup95_log_tempo_exato"] is not None
             and c["sup95_log_tempo_exato"] < 0
             and c["razao_bytes_mediana_exata"] is not None
             and c["razao_bytes_mediana_exata"] <= 0.92
             and c["diff_loss_final_medio"] is not None
             and c["diff_loss_final_medio"] <= -0.010
             and c["vitorias_loss"] >= 9
             and c["params_desvio_frac"] is not None
             and c["params_desvio_frac"] <= 0.002)
    if forte:
        return "promove"
    med = c["limite_tempo_mediano"]
    diff = c["diff_loss_final_medio"]
    if med is not None and diff is not None and med <= 0.97 \
            and diff <= -0.005:
        return "sinal_sem_promocao"
    if (diff is not None and diff >= 0) \
            or (med is not None and med >= 1.0) \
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
        if d.get("experimento") != "VOCAB-ALEM":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    comparacoes, vereditos = {}, {}
    for braco in CANDIDATOS:
        c = comparar(pares, BASE, braco)
        comparacoes[braco] = c
        vereditos[braco] = veredito_candidato(c)
    adjacentes = {f"{a}->{b}": comparar(pares, a, b)
                  for a, b in ADJACENTES}
    promovidos = [b for b in CANDIDATOS if vereditos[b] == "promove"]
    vencedor = min(
        promovidos,
        key=lambda b: comparacoes[b]["razao_tempo_mediana_exata"],
        default=None)
    geral = (f"promove_{vencedor}" if vencedor else
             "sinal_sem_promocao" if "sinal_sem_promocao"
             in vereditos.values() else
             "teto_32768" if all(v == "rejeita_na_receita"
                                 for v in vereditos.values())
             else "inconclusivo")
    print(json.dumps({"comparacoes": comparacoes,
                      "vereditos": vereditos,
                      "adjacentes": adjacentes,
                      "veredito_geral": geral,
                      "vencedor": vencedor,
                      "determinismo_ok": determinismo_ok,
                      "divergencia_reavaliacao_max": div_max},
                     indent=1))


if __name__ == "__main__":
    main()
