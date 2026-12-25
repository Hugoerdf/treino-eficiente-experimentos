"""Gates confirmacao FFN ReLU2 sobre BPE8192 ISO e LARGO.

Comparacao primaria por geometria: <GEO>_RELU2 vs <GEO>_GELU,
mesmo job/seed/init/dados/orcamento. Endpoint: loss_byte final
(1200 passos) + tempo/tokens/bytes ate alvo primario 1,75.

avanca (por geometria) so com tudo: 12/12 validos, zero erros,
diff loss final medio <=-0,010, >=9/12 vitorias de loss, alvo
>=10/12 nos dois bracos, razao mediana tempo-ate-alvo <=0,90,
tokens <=0,90, bytes <=0,92, >=9/12 vitorias de tempo,
sup95(log tempo)<0.
sinal: diff<=-0,005 e (tempo mediano<=0,97 ou, sob censura do
GELU, limite superior mediano da razao<=0,97), sem fechar avanca.
rejeita: diff>=+0,005 ou tempo mediano>=1,05.
incompleto: <12 pares validos (nunca promove). Caso contrario
inconclusivo.
Censura: razao exata so com alvo nos dois; ReLU2 chega e GELU nao
= vitoria de tempo + limite superior registado (tempo_relu2 /
tempo_total_gelu); GELU chega e ReLU2 nao = derrota; nenhum chega
= sem razao, decide qualidade a orcamento igual. Nunca razao
inventada e censura sozinha nao promove (avanca exige >=10/12
alvo nos dois).
Geral: confirma_forte = avanca nas duas geometrias;
confirma_largo = avanca no LARGO e ISO nao rejeita (peca entra na
pilha LARGO, interacao registada); avanca_so_iso / avanca_so_largo
quando a outra rejeita; sinal/rejeita/incompleto/inconclusivo nos
restantes. Interacao = diff_LARGO - diff_ISO e razao das razoes
de tempo (diagnostico, sem gate proprio). Determinismo >1e-4
marca determinismo_ok=false sem mudar veredito pareado.
"""
import glob, json, math, statistics

SEEDS = list(range(6700, 6712))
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


def _alvo(resultado):
    return resultado.get("alvos", {}).get(str(ALVO)) or {
        "alcancou": resultado.get("alcancou", False),
        "tempo_ate_alvo_s": resultado.get("tempo_ate_alvo_s"),
        "tokens_ate_alvo": resultado.get("tokens_ate_alvo"),
        "bytes_ate_alvo": resultado.get("bytes_ate_alvo")}


def comparar(pares, geometria):
    gelu, relu2 = f"{geometria}_GELU", f"{geometria}_RELU2"
    diffs, vitorias_loss = [], 0
    razoes_t, razoes_tok, razoes_b, razoes_total = [], [], [], []
    limites_sup, vitorias_tempo = [], 0
    alc_gelu, alc_relu2, erros, validos = 0, 0, 0, 0
    q_gelu, q_relu2, rms_gelu, rms_relu2 = [], [], [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(gelu), r.get(relu2)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        validos += 1
        diffs.append(c["loss_byte_final"] - b["loss_byte_final"])
        vitorias_loss += c["loss_byte_final"] < b["loss_byte_final"]
        razoes_total.append(c["tempo_treino_s"] / b["tempo_treino_s"])
        if b.get("q_ativo_final") is not None:
            q_gelu.append(b["q_ativo_final"])
        if c.get("q_ativo_final") is not None:
            q_relu2.append(c["q_ativo_final"])
        if b.get("ativacao_rms_final") is not None:
            rms_gelu.append(b["ativacao_rms_final"])
        if c.get("ativacao_rms_final") is not None:
            rms_relu2.append(c["ativacao_rms_final"])
        ab, ac = _alvo(b), _alvo(c)
        alc_gelu += bool(ab["alcancou"])
        alc_relu2 += bool(ac["alcancou"])
        if ab["alcancou"] and ac["alcancou"]:
            razoes_t.append(ac["tempo_ate_alvo_s"]
                            / ab["tempo_ate_alvo_s"])
            razoes_tok.append(ac["tokens_ate_alvo"]
                              / ab["tokens_ate_alvo"])
            razoes_b.append(ac["bytes_ate_alvo"]
                            / ab["bytes_ate_alvo"])
            vitorias_tempo += (ac["tempo_ate_alvo_s"]
                               < ab["tempo_ate_alvo_s"])
        elif ac["alcancou"]:
            vitorias_tempo += 1
            limites_sup.append(ac["tempo_ate_alvo_s"]
                               / b["tempo_treino_s"])
    med = lambda xs: statistics.median(xs) if xs else None
    return {"geometria": geometria, "validos": validos,
            "erros": erros,
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "vitorias_loss": vitorias_loss,
            "alcancou_gelu": alc_gelu, "alcancou_relu2": alc_relu2,
            "razao_tempo_mediana": med(razoes_t),
            "razao_tokens_mediana": med(razoes_tok),
            "razao_bytes_mediana": med(razoes_b),
            "razao_tempo_total_mediana": med(razoes_total),
            "limite_superior_razao_censura": med(limites_sup),
            "vitorias_tempo": vitorias_tempo,
            "sup95_log_tempo": _sup95_log(razoes_t) if razoes_t else None,
            "q_ativo_gelu_mediano": med(q_gelu),
            "q_ativo_relu2_mediano": med(q_relu2),
            "ativacao_rms_gelu_mediano": med(rms_gelu),
            "ativacao_rms_relu2_mediano": med(rms_relu2)}


def veredito(c):
    if c["validos"] != 12 or c["erros"] != 0:
        return "incompleto"
    diff, med = c["diff_loss_final_medio"], c["razao_tempo_mediana"]
    forte = (
        diff is not None and diff <= -0.010
        and c["vitorias_loss"] >= 9
        and c["alcancou_gelu"] >= 10 and c["alcancou_relu2"] >= 10
        and med is not None and med <= 0.90
        and c["razao_tokens_mediana"] is not None
        and c["razao_tokens_mediana"] <= 0.90
        and c["razao_bytes_mediana"] is not None
        and c["razao_bytes_mediana"] <= 0.92
        and c["vitorias_tempo"] >= 9
        and c["sup95_log_tempo"] is not None
        and c["sup95_log_tempo"] < 0)
    if forte:
        return "avanca"
    tempo_sinal = med if med is not None else \
        c["limite_superior_razao_censura"]
    if diff is not None and diff <= -0.005 \
            and tempo_sinal is not None and tempo_sinal <= 0.97:
        return "sinal"
    if (diff is not None and diff >= 0.005) \
            or (med is not None and med >= 1.05):
        return "rejeita"
    return "inconclusivo"


def veredito_geral(vereditos):
    iso, largo = vereditos["ISO"], vereditos["LARGO"]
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
    if "incompleto" in (iso, largo):
        return "incompleto"
    if "sinal" in (iso, largo):
        return "sinal"
    if iso == largo == "rejeita":
        return "rejeita"
    return "inconclusivo"


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "RELU2-CONFIRMACAO-8192":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    comparacoes = [comparar(pares, g) for g in GEOMETRIAS]
    vereditos = {c["geometria"]: veredito(c) for c in comparacoes}
    por_geo = {c["geometria"]: c for c in comparacoes}
    interacao = {}
    if por_geo["ISO"]["diff_loss_final_medio"] is not None \
            and por_geo["LARGO"]["diff_loss_final_medio"] is not None:
        interacao["diff_largo_menos_iso"] = round(
            por_geo["LARGO"]["diff_loss_final_medio"]
            - por_geo["ISO"]["diff_loss_final_medio"], 4)
    if por_geo["ISO"]["razao_tempo_mediana"] \
            and por_geo["LARGO"]["razao_tempo_mediana"]:
        interacao["razao_tempo_largo_sobre_iso"] = round(
            por_geo["LARGO"]["razao_tempo_mediana"]
            / por_geo["ISO"]["razao_tempo_mediana"], 4)
    print(json.dumps(
        {"experimento": "RELU2-CONFIRMACAO-8192", "alvo": ALVO,
         "comparacoes": comparacoes, "vereditos": vereditos,
         "interacao": interacao,
         "veredito_geral": veredito_geral(vereditos),
         "determinismo_ok": determinismo_ok,
         "divergencia_maxima": div_max}, indent=1))


if __name__ == "__main__":
    main()
