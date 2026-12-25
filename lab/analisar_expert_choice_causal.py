"""Gates Expert Choice causal ISO/LARGO.

Primario por geometria: EC_CAUSAL vs BASE. Atribuicao:
EC_CAUSAL vs AUXFREE e AUXFREE vs BASE. ISO_EC_ORIGINAL e
sempre invalido (selecao sobre batch/futuro), nunca promove.
avanca exige sonda causal 12/12, diff<=-0,005, alvo>=10/12,
tempo<=0,90, tokens<=0,90, bytes<=0,92, >=9/12 tempo,
sup95(log)<0, cobertura>=0,90, experts/token em [1,8;2,2],
mortos0, overflow0. Se AUXFREE for melhor que EC, veredito
avanca_mas_auxfree_melhor (preferir aux-free).
"""
import glob, json, math, statistics

SEEDS = list(range(6800, 6812))
GEOMETRIAS = ["ISO", "LARGO"]
ALVO = 1.75


def _sup95_log(razoes):
    logs = [math.log(r) for r in razoes]
    n = len(logs)
    if n < 2:
        return None
    media = sum(logs) / n
    sd = math.sqrt(sum((x - media) ** 2 for x in logs) / (n - 1))
    t95 = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return media + t95 * sd / math.sqrt(n)


def _alvo(r):
    return r.get("alvos", {}).get(str(ALVO)) or {
        "alcancou": r.get("alcancou", False),
        "tempo_ate_alvo_s": r.get("tempo_ate_alvo_s"),
        "tokens_ate_alvo": r.get("tokens_ate_alvo"),
        "bytes_ate_alvo": r.get("bytes_ate_alvo")}


def comparar(pares, base, cand):
    diffs, rt, rtok, rb, rtotal, limites = [], [], [], [], [], []
    vloss = vtempo = alc_b = alc_c = erros = validos = 0
    sonda_ok = 0
    cob, ept, mortos, overflow = [], [], [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(base), r.get(cand)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        validos += 1
        diffs.append(c["loss_byte_final"] - b["loss_byte_final"])
        vloss += c["loss_byte_final"] < b["loss_byte_final"]
        rtotal.append(c["tempo_treino_s"] / b["tempo_treino_s"])
        sonda_ok += bool(c.get("sonda_causal", {}).get("passa"))
        if c.get("moe"):
            cob.append(c["moe"]["cobertura_media"])
            ept.append(c["moe"]["experts_por_token"])
            mortos.append(c["moe"]["experts_mortos"])
            overflow.append(c["moe"]["overflow_medio"])
        ab, ac = _alvo(b), _alvo(c)
        alc_b += bool(ab["alcancou"])
        alc_c += bool(ac["alcancou"])
        if ab["alcancou"] and ac["alcancou"]:
            rt.append(ac["tempo_ate_alvo_s"] / ab["tempo_ate_alvo_s"])
            rtok.append(ac["tokens_ate_alvo"] / ab["tokens_ate_alvo"])
            rb.append(ac["bytes_ate_alvo"] / ab["bytes_ate_alvo"])
            vtempo += ac["tempo_ate_alvo_s"] < ab["tempo_ate_alvo_s"]
        elif ac["alcancou"]:
            vtempo += 1
            limites.append(ac["tempo_ate_alvo_s"] / b["tempo_treino_s"])
    med = lambda xs: statistics.median(xs) if xs else None
    return {"base": base, "candidato": cand, "validos": validos,
            "erros": erros, "sonda_ok": sonda_ok,
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "vitorias_loss": vloss,
            "alcancou_base": alc_b, "alcancou_candidato": alc_c,
            "razao_tempo_mediana": med(rt),
            "razao_tokens_mediana": med(rtok),
            "razao_bytes_mediana": med(rb),
            "razao_tempo_total_mediana": med(rtotal),
            "limite_superior_censura": med(limites),
            "vitorias_tempo": vtempo,
            "sup95_log_tempo": _sup95_log(rt) if rt else None,
            "cobertura_mediana": med(cob),
            "experts_por_token_mediano": med(ept),
            "experts_mortos_mediano": med(mortos),
            "overflow_mediano": med(overflow)}


def veredito_ec(c, atribuicao):
    if c["validos"] != 12 or c["erros"]:
        return "incompleto"
    if c["sonda_ok"] != 12:
        return "invalido_causalidade"
    diff, med = c["diff_loss_final_medio"], c["razao_tempo_mediana"]
    forte = (diff is not None and diff <= -0.005
             and c["alcancou_base"] >= 10
             and c["alcancou_candidato"] >= 10
             and med is not None and med <= 0.90
             and c["razao_tokens_mediana"] is not None
             and c["razao_tokens_mediana"] <= 0.90
             and c["razao_bytes_mediana"] is not None
             and c["razao_bytes_mediana"] <= 0.92
             and c["vitorias_tempo"] >= 9
             and c["sup95_log_tempo"] is not None
             and c["sup95_log_tempo"] < 0
             and c["cobertura_mediana"] is not None
             and c["cobertura_mediana"] >= 0.90
             and c["experts_por_token_mediano"] is not None
             and 1.8 <= c["experts_por_token_mediano"] <= 2.2
             and c["experts_mortos_mediano"] == 0
             and c["overflow_mediano"] == 0.0)
    if forte:
        if atribuicao == "ec_pior_que_auxfree":
            return "avanca_mas_auxfree_melhor"
        return "avanca"
    tempo = med if med is not None else c["limite_superior_censura"]
    if diff is not None and diff <= -0.005 and tempo is not None \
            and tempo <= 0.97:
        return "sinal"
    if (diff is not None and diff >= 0.005) or \
            (med is not None and med >= 1.05):
        return "rejeita"
    return "inconclusivo"


def atribuicao(c):
    """EC_CAUSAL vs AUXFREE."""
    if c["validos"] != 12:
        return "incompleto"
    diff, med = c["diff_loss_final_medio"], c["razao_tempo_mediana"]
    if diff is not None and diff <= -0.005 and med is not None \
            and med <= 0.97:
        return "ec_atribuido"
    if diff is not None and diff <= 0.005 and med is not None \
            and med <= 1.03:
        return "ec_neutro"
    return "ec_pior_que_auxfree"


def veredito_geral(v):
    iso, largo = v["ISO"], v["LARGO"]
    if iso == largo == "avanca":
        return "confirma_forte"
    if largo == "avanca" and iso != "rejeita":
        return "confirma_largo"
    if largo == "avanca":
        return "avanca_so_largo"
    if iso == "avanca" and largo != "rejeita":
        return "avanca_iso_largo_pendente"
    if iso == "avanca":
        return "avanca_so_iso"
    if "invalido_causalidade" in (iso, largo):
        return "invalido_causalidade"
    if "incompleto" in (iso, largo):
        return "incompleto"
    if "avanca_mas_auxfree_melhor" in (iso, largo):
        return "preferir_auxfree"
    if "sinal" in (iso, largo):
        return "sinal"
    if iso == largo == "rejeita":
        return "rejeita"
    return "inconclusivo"


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    sondas_original = []
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "EXPERT-CHOICE-CAUSAL-8192":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
            if r.get("condicao") == "ISO_EC_ORIGINAL" \
                    and r.get("sonda_causal"):
                sondas_original.append(
                    r["sonda_causal"]["dif_max_prefixo"])
    comparacoes, vereditos = {}, {}
    for g in GEOMETRIAS:
        ec_base = comparar(pares, f"{g}_BASE", f"{g}_EC_CAUSAL")
        ec_aux = comparar(pares, f"{g}_AUXFREE", f"{g}_EC_CAUSAL")
        aux_base = comparar(pares, f"{g}_BASE", f"{g}_AUXFREE")
        atr = atribuicao(ec_aux)
        comparacoes[g] = {"ec_vs_base": ec_base,
                          "ec_vs_auxfree": ec_aux,
                          "auxfree_vs_base": aux_base,
                          "atribuicao": atr}
        vereditos[g] = veredito_ec(ec_base, atr)
    print(json.dumps({
        "experimento": "EXPERT-CHOICE-CAUSAL-8192", "alvo": ALVO,
        "comparacoes": comparacoes, "vereditos": vereditos,
        "veredito_geral": veredito_geral(vereditos),
        "ec_original": {"veredito": "invalido_nao_causal",
                        "sonda_dif_mediana":
                            statistics.median(sondas_original)
                            if sondas_original else None,
                        "n_sondas": len(sondas_original)},
        "determinismo_ok": determinismo_ok,
        "divergencia_maxima": div_max}, indent=1))


if __name__ == "__main__":
    main()
