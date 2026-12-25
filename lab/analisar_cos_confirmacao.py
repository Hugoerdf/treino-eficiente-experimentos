"""Gates confirmacao COS sobre BPE8192 ISO e LARGO.

Por geometria (ISO, LARGO) e horizonte declarado (600, 1200):
COS<h> vs CONST_PICO (controle do screening) e vs CONST_AREA
(constante com a mesma area acumulada de LR no horizonte: a 600
iguala COS600, a 1200 iguala COS1200). Endpoint primario: loss no
passo do horizonte declarado (curva, checkpoint exato) + tempo/
tokens/bytes ate alvo primario 1,75 interpolados da curva.

avanca (por geometria/horizonte) so com tudo, vs CONST_PICO:
12/12 validos, zero erros, diff loss no horizonte <=-0,010,
>=9/12 vitorias de loss, alvo >=10/12 nos dois, razao mediana
tempo-ate-alvo <=0,90, tokens <=0,90, bytes <=0,92, >=9/12
vitorias de tempo, sup95(log tempo)<0; E vs CONST_AREA:
diff <=-0,005, >=8/12 vitorias de loss, razao tempo <=0,95.
Ganhar do pico e nao da area = artefato_area (ganho e area total,
nao forma do schedule). sinal: vs pico diff<=-0,005 e tempo<=0,97
sem fechar o forte. rejeita: diff vs pico >=+0,005 ou tempo>=1,05.
Censura: razao so com alvo nos dois; alvo so no COS = vitoria de
tempo + limite superior registado; alvo so no controle = derrota.
Nunca razao inventada. COS600 estendido a 1200 (piso) e COS1200
lido a 600 sao diagnosticos de artefato de horizonte, sem gate:
se COS600 avanca a 600 mas COS1200 nao avanca a 1200, veredito
geral marca artefato_horizonte_suspeito. Determinismo >1e-4 marca
determinismo_ok=false sem mudar veredito pareado.
"""
import glob, json, math, statistics

SEEDS = list(range(6600, 6612))
GEOMETRIAS = ["ISO", "LARGO"]
HORIZONTES = [600, 1200]
ALVO = 1.75
BATCH, CTX = 8, 35


def _sup95_log(razoes):
    logs = [math.log(r) for r in razoes]
    n = len(logs)
    if n < 2:
        return None
    media = sum(logs) / n
    sd = math.sqrt(sum((x - media) ** 2 for x in logs) / (n - 1))
    t95 = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return media + t95 * sd / math.sqrt(n)


def _loss_no_passo(resultado, passo):
    seq_alvo = passo * BATCH
    for ponto in resultado["curva"]:
        if ponto["seq"] == seq_alvo:
            return ponto["loss_byte"]
    return None


def _alvo(resultado):
    return resultado.get("alvos", {}).get(str(ALVO)) or {
        "alcancou": resultado.get("alcancou", False),
        "tempo_ate_alvo_s": resultado.get("tempo_ate_alvo_s"),
        "tokens_ate_alvo": resultado.get("tokens_ate_alvo"),
        "bytes_ate_alvo": resultado.get("bytes_ate_alvo")}


def comparar(pares, geometria, horizonte, controle):
    cos = f"{geometria}_COS{horizonte}"
    ctrl = f"{geometria}_{controle}"
    diffs, vitorias_loss = [], 0
    razoes_t, razoes_tok, razoes_b, limites_sup = [], [], [], []
    vitorias_tempo, alc_ctrl, alc_cos = 0, 0, 0
    erros, validos = 0, 0
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(ctrl), r.get(cos)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        lb = _loss_no_passo(b, horizonte)
        lc = _loss_no_passo(c, horizonte)
        if lb is None or lc is None:
            erros += 1
            continue
        validos += 1
        diffs.append(lc - lb)
        vitorias_loss += lc < lb
        ab, ac = _alvo(b), _alvo(c)
        alc_ctrl += bool(ab["alcancou"])
        alc_cos += bool(ac["alcancou"])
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
    return {"geometria": geometria, "horizonte": horizonte,
            "controle": controle, "validos": validos,
            "erros": erros,
            "diff_loss_horizonte_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "vitorias_loss": vitorias_loss,
            "alcancou_controle": alc_ctrl, "alcancou_cos": alc_cos,
            "razao_tempo_mediana": med(razoes_t),
            "razao_tokens_mediana": med(razoes_tok),
            "razao_bytes_mediana": med(razoes_b),
            "limite_superior_razao_censura": med(limites_sup),
            "vitorias_tempo": vitorias_tempo,
            "sup95_log_tempo": _sup95_log(razoes_t) if razoes_t else None}


def veredito(c_pico, c_area):
    """c_pico/c_area: comparar() do mesmo COS vs cada controle."""
    forte_pico = (
        c_pico["validos"] == 12 and c_pico["erros"] == 0
        and c_pico["diff_loss_horizonte_medio"] is not None
        and c_pico["diff_loss_horizonte_medio"] <= -0.010
        and c_pico["vitorias_loss"] >= 9
        and c_pico["alcancou_controle"] >= 10
        and c_pico["alcancou_cos"] >= 10
        and c_pico["razao_tempo_mediana"] is not None
        and c_pico["razao_tempo_mediana"] <= 0.90
        and c_pico["razao_tokens_mediana"] is not None
        and c_pico["razao_tokens_mediana"] <= 0.90
        and c_pico["razao_bytes_mediana"] is not None
        and c_pico["razao_bytes_mediana"] <= 0.92
        and c_pico["vitorias_tempo"] >= 9
        and c_pico["sup95_log_tempo"] is not None
        and c_pico["sup95_log_tempo"] < 0)
    forte_area = (
        c_area["validos"] == 12 and c_area["erros"] == 0
        and c_area["diff_loss_horizonte_medio"] is not None
        and c_area["diff_loss_horizonte_medio"] <= -0.005
        and c_area["vitorias_loss"] >= 8
        and c_area["razao_tempo_mediana"] is not None
        and c_area["razao_tempo_mediana"] <= 0.95)
    if forte_pico and forte_area:
        return "avanca"
    if forte_pico and not forte_area:
        return "artefato_area"
    med = c_pico["razao_tempo_mediana"]
    diff = c_pico["diff_loss_horizonte_medio"]
    if diff is not None and med is not None \
            and diff <= -0.005 and med <= 0.97:
        return "sinal"
    if (diff is not None and diff >= 0.005) \
            or (med is not None and med >= 1.05):
        return "rejeita"
    return "inconclusivo"


def diagnostico_horizonte(pares, geometria):
    """Loss media a 600/1200 de cada schedule (sem gate)."""
    saida = {}
    for sc in ["CONST_PICO", "CONST_AREA", "COS600", "COS1200"]:
        braco = f"{geometria}_{sc}"
        for passo in (300, 600, 900, 1200):
            vals = []
            for seed in SEEDS:
                r = pares.get(seed, {}).get(braco)
                if r and "erro" not in r:
                    v = _loss_no_passo(r, passo)
                    if v is not None:
                        vals.append(v)
            saida[f"{braco}@{passo}"] = (
                round(sum(vals) / len(vals), 4) if vals else None)
    return saida


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "COS-CONFIRMACAO-8192":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    comparacoes, vereditos = [], {}
    for g in GEOMETRIAS:
        for h in HORIZONTES:
            c_pico = comparar(pares, g, h, "CONST_PICO")
            c_area = comparar(pares, g, h, "CONST_AREA")
            comparacoes += [c_pico, c_area]
            vereditos[f"{g}_COS{h}"] = veredito(c_pico, c_area)
    avanca = [k for k, v in vereditos.items() if v == "avanca"]
    if all(vereditos[f"{g}_COS1200"] == "avanca" for g in GEOMETRIAS) \
            and all(vereditos[f"{g}_COS600"] in ("avanca", "sinal")
                    for g in GEOMETRIAS):
        geral = "confirma_forte"
    elif vereditos["LARGO_COS1200"] == "avanca" \
            and vereditos["LARGO_COS600"] in ("avanca", "sinal"):
        geral = "confirma_largo"
    elif any(v == "artefato_area" for v in vereditos.values()):
        geral = "artefato_area"
    elif any(vereditos[f"{g}_COS600"] == "avanca"
             and vereditos[f"{g}_COS1200"] != "avanca"
             for g in GEOMETRIAS):
        geral = "artefato_horizonte_suspeito"
    elif avanca:
        geral = "avanco_parcial"
    elif any(v == "sinal" for v in vereditos.values()):
        geral = "sinal"
    elif all(v == "rejeita" for v in vereditos.values()):
        geral = "rejeita"
    else:
        geral = "inconclusivo"
    print(json.dumps({
        "comparacoes": comparacoes, "vereditos": vereditos,
        "avanca": avanca, "veredito_geral": geral,
        "diagnostico_horizonte": {
            g: diagnostico_horizonte(pares, g) for g in GEOMETRIAS},
        "determinismo_ok": determinismo_ok,
        "divergencia_reavaliacao_max": div_max}, indent=1))


if __name__ == "__main__":
    main()
