"""Gates campeao direto vs BASE_8192 original.

Comparacoes: sem_moe_vs_base, ec_vs_base (primario),
ec_vs_sem_moe (atribuicao MoE). Alvo primario 1,60.

promove (vs base): 12/12, sonda12/12, diff<=-0,10,
alvo>=10/12 nos dois, tempo<=0,25, tokens<=0,25,
bytes<=0,25, >=10/12 vitorias tempo, sup95(log)<0;
EC ainda cobertura>=0,90, experts/token[1,8;2,2],
mortos0, overflow0. Censura direita da base vira limite
superior registado e NUNCA promove sozinha (gate exige
razao exata); censura esquerda do campeao idem registada.
Atribuicao EC avanca: diff<=-0,005, tempo<=0,90,
>=9/12, sup95<0, guardas MoE.

Distancia maior prova (ilustrativa, nao prova): ganho=
1/razao_tempo; referencia antiga 2,45x (ctx50 Kaggle,
1B tokens/5h) dividida pelo ganho medido aqui (ctx~32-35
CPU) da distancia restante SE o ganho transferisse --
transferencia nao provada, ctx512/GPU por medir.
"""
import glob, json, math, statistics
SEEDS = list(range(7200, 7212)); ALVO = 1.60
BRACOS = ["BASE_8192", "CAMPEAO_SEM_MOE", "CAMPEAO_EC"]
PARES = [("sem_moe_vs_base", "BASE_8192", "CAMPEAO_SEM_MOE"),
         ("ec_vs_base", "BASE_8192", "CAMPEAO_EC"),
         ("ec_vs_sem_moe", "CAMPEAO_SEM_MOE", "CAMPEAO_EC")]
DISTANCIA_REF = 2.45  # 50M/5h, ctx50 Kaggle (2026-12-25)


def _sup95_log(rs):
    if len(rs) < 2:
        return None
    logs = [math.log(r) for r in rs]; n = len(logs)
    m = sum(logs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in logs) / (n - 1))
    t = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return m + t * sd / math.sqrt(n)


def _alvo(r):
    return r.get("alvos", {}).get(str(ALVO)) or {
        "alcancou": r.get("alcancou", False),
        "censura_esquerda": r.get("censura_esquerda", False),
        "tempo_ate_alvo_s": r.get("tempo_ate_alvo_s"),
        "tokens_ate_alvo": r.get("tokens_ate_alvo"),
        "bytes_ate_alvo": r.get("bytes_ate_alvo")}


def comparar(pares, base, cand):
    diffs = []; rt = []; rtok = []; rb = []; rtotal = []; limites = []
    vloss = vtempo = alc_b = alc_c = erros = validos = sonda_ok = 0
    cens_esq_c = 0
    cob = []; ept = []; mortos = []; overflow = []
    for seed in SEEDS:
        r = pares.get(seed, {}); b, c = r.get(base), r.get(cand)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1; continue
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
        alc_b += bool(ab["alcancou"]); alc_c += bool(ac["alcancou"])
        cens_esq_c += bool(ac.get("censura_esquerda"))
        if ab["alcancou"] and ac["alcancou"]:
            rt.append(ac["tempo_ate_alvo_s"] / ab["tempo_ate_alvo_s"])
            rtok.append(ac["tokens_ate_alvo"] / ab["tokens_ate_alvo"])
            rb.append(ac["bytes_ate_alvo"] / ab["bytes_ate_alvo"])
            vtempo += ac["tempo_ate_alvo_s"] < ab["tempo_ate_alvo_s"]
        elif ac["alcancou"]:
            vtempo += 1
            limites.append(ac["tempo_ate_alvo_s"] / b["tempo_treino_s"])
    med = lambda xs: statistics.median(xs) if xs else None
    razao = med(rt)
    return {"base": base, "candidato": cand, "validos": validos,
            "erros": erros, "sonda_ok": sonda_ok,
            "diff_loss_final_medio": sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "vitorias_loss": vloss, "alcancou_base": alc_b,
            "alcancou_candidato": alc_c,
            "censura_esquerda_candidato": cens_esq_c,
            "razao_tempo_mediana": razao,
            "razao_tokens_mediana": med(rtok),
            "razao_bytes_mediana": med(rb),
            "razao_tempo_total_mediana": med(rtotal),
            "limite_superior_censura": med(limites),
            "vitorias_tempo": vtempo,
            "sup95_log_tempo": _sup95_log(rt) if rt else None,
            "cobertura_mediana": med(cob),
            "experts_por_token_mediano": med(ept),
            "experts_mortos_mediano": med(mortos),
            "overflow_mediano": med(overflow),
            "ganho_tempo_vs_base": (1.0 / razao) if razao else None,
            "distancia_restante_ilustrativa":
                (DISTANCIA_REF * razao) if razao else None}


def _guardas_moe(c):
    return (c["cobertura_mediana"] is not None
            and c["cobertura_mediana"] >= 0.90
            and c["experts_por_token_mediano"] is not None
            and 1.8 <= c["experts_por_token_mediano"] <= 2.2
            and c["experts_mortos_mediano"] == 0
            and c["overflow_mediano"] is not None
            and c["overflow_mediano"] <= 0.0)


def veredito_vs_base(c, moe=False):
    if c["validos"] != 12 or c["erros"]:
        return "incompleto"
    if c["sonda_ok"] != 12:
        return "invalido_causalidade"
    diff, med = c["diff_loss_final_medio"], c["razao_tempo_mediana"]
    forte = (diff is not None and diff <= -0.10
             and c["alcancou_base"] >= 10
             and c["alcancou_candidato"] >= 10
             and med is not None and med <= 0.25
             and c["razao_tokens_mediana"] is not None
             and c["razao_tokens_mediana"] <= 0.25
             and c["razao_bytes_mediana"] is not None
             and c["razao_bytes_mediana"] <= 0.25
             and c["vitorias_tempo"] >= 10
             and c["sup95_log_tempo"] is not None
             and c["sup95_log_tempo"] < 0)
    if moe:
        forte = forte and _guardas_moe(c)
    if forte:
        return "promove"
    tempo = med if med is not None else c["limite_superior_censura"]
    if diff is not None and diff <= -0.05 and tempo is not None \
            and tempo <= 0.50:
        return "sinal_forte"
    if (diff is not None and diff >= 0.005) or \
            (med is not None and med >= 1.05):
        return "rejeita"
    return "inconclusivo"


def veredito_atribuicao(c):
    if c["validos"] != 12 or c["erros"]:
        return "incompleto"
    if c["sonda_ok"] != 12:
        return "invalido_causalidade"
    diff, med = c["diff_loss_final_medio"], c["razao_tempo_mediana"]
    if (diff is not None and diff <= -0.005
            and med is not None and med <= 0.90
            and c["vitorias_tempo"] >= 9
            and c["sup95_log_tempo"] is not None
            and c["sup95_log_tempo"] < 0
            and _guardas_moe(c)):
        return "ec_avanca"
    if diff is not None and diff <= 0.0 and med is not None \
            and med <= 0.97:
        return "ec_sinal"
    if (diff is not None and diff >= 0.005) or \
            (med is not None and med >= 1.05):
        return "ec_rejeita"
    return "ec_inconclusivo"


def veredito_geral(verd):
    if "invalido_causalidade" in verd.values():
        return "invalido_causalidade"
    if "incompleto" in verd.values():
        return "incompleto"
    if verd["ec_vs_base"] == "promove" \
            and verd["ec_vs_sem_moe"] == "ec_avanca":
        return "promove_campeao_ec"
    if verd["ec_vs_base"] == "promove":
        return "promove_campeao_ec_moe_nao_atribuido"
    if verd["sem_moe_vs_base"] == "promove":
        return "promove_campeao_sem_moe"
    if "sinal_forte" in (verd["sem_moe_vs_base"], verd["ec_vs_base"]):
        return "sinal_forte_campeao"
    if verd["ec_vs_base"] == "rejeita" \
            and verd["sem_moe_vs_base"] == "rejeita":
        return "rejeita_campeao"
    return "inconclusivo"


def main():
    pares = {}; determinismo_ok = True; div_max = 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "CAMPEAO-DIRETO":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    comp = {nome: comparar(pares, b, c) for nome, b, c in PARES}
    verd = {"sem_moe_vs_base": veredito_vs_base(comp["sem_moe_vs_base"]),
            "ec_vs_base": veredito_vs_base(comp["ec_vs_base"], moe=True),
            "ec_vs_sem_moe": veredito_atribuicao(comp["ec_vs_sem_moe"])}
    print(json.dumps({"experimento": "CAMPEAO-DIRETO", "alvo": ALVO,
                      "comparacoes": comp, "vereditos": verd,
                      "veredito_geral": veredito_geral(verd),
                      "determinismo_ok": determinismo_ok,
                      "divergencia_maxima": div_max}, indent=1))


if __name__ == "__main__":
    main()
