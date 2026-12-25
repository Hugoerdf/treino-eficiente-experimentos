"""Gates confirmacao MOE Expert Threshold contra BPE8192 ISO.

Primario MOE_ET vs BASE (mesmo job/seed, alvo loss/byte<=1,82):
  avanca  12/12 validos, zero erros, ambos alcancam >=10/12,
          razao mediana tempo-ate-alvo <=0,95, >=9/12 vitorias,
          sup95(log razao tempo)<0, diff loss final <=+0,005,
          e guardas ET: overflow mediano <5%, esp/token mediano
          em [1,6; 2,4], carga max/min mediano <1,5, experts
          mortos mediano 0.
  sinal   tempo<=1,0 e diff<=-0,005 (qualidade sem tempo), ou
          tempo<=0,97 e diff<=+0,005 sem fechar o forte
          (guardas ok). Loss pior nunca e sinal.
  rejeita tempo>=1,05 ou diff>=+0,010, ou guarda ET violada
          com tempo>=1,0 (roteamento fora da banda nao promove).
  inconclusivo resto (inclui censura que impede razoes).

Atribuicao MOE_ET vs MOE_AUXFREE (mesma geometria/init; isola o
roteamento do efeito generico MoE):
  et_atribuido  diff loss <=-0,005 e >=8/12 vitorias de loss, ou
                tempo<=0,95 e >=9/12 vitorias de tempo e
                diff<=+0,005.
  et_pior       diff>=+0,010 ou tempo>=1,05.
  et_neutro     |diff|<0,005 e tempo em [0,97; 1,03].
  inconclusivo  resto.
MOE_AUXFREE vs BASE tambem reportado (replicacao da peca
pilha-v2 em seeds novas), com o mesmo gate primario e guardas
MoE (overflow/carga/mortos, sem banda esp/token: top2 fixo).

Recomendacao: se MOE_ET avanca vs BASE mas et_pior vs
MOE_AUXFREE, o aux-free e a peca preferida — declarado, nao
escondido atras do primario.
Decomposicao por comparacao: ganho_tempo = ganho_bytes x
ganho_bytes_por_segundo (identidade medida, medianas).
Determinismo: divergencia_reavaliacao>1e-4 marca
determinismo_ok=false. Censura: par sem alvo nos dois nao entra
nas razoes; alvo so num braco conta vitoria/derrota, sem razao
inventada.
"""
import glob, json, math, statistics

SEEDS = list(range(6400, 6412))
BASE = "BASE"
ET = "MOE_ET"
AUXFREE = "MOE_AUXFREE"


def _sup95_log(razoes):
    logs = [math.log(r) for r in razoes]
    n = len(logs)
    if n < 2:
        return None
    media = sum(logs) / n
    sd = math.sqrt(sum((x - media) ** 2 for x in logs) / (n - 1))
    t95 = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return media + t95 * sd / math.sqrt(n)


def _med(xs):
    return statistics.median(xs) if xs else None


def comparar(pares, braco, referencia=BASE):
    razoes_t, razoes_b, ganhos_thr = [], [], []
    vitorias, vitorias_loss = 0, 0
    alc_ref, alc_braco = 0, 0
    diffs, erros, validos = [], 0, 0
    overflows, coberturas, cargas_mm, mortos = [], [], [], []
    esps, sems = [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(referencia), r.get(braco)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        validos += 1
        diffs.append(c["loss_byte_final"] - b["loss_byte_final"])
        vitorias_loss += c["loss_byte_final"] < b["loss_byte_final"]
        alc_ref += bool(b["alcancou"])
        alc_braco += bool(c["alcancou"])
        if c.get("moe"):
            overflows.append(c["moe"]["overflow_medio"])
            coberturas.append(c["moe"]["cobertura_media"])
            cargas_mm.append(c["moe"]["carga_max_min"])
            mortos.append(c["moe"]["experts_mortos"])
            esps.append(c["moe"]["esp_por_token_medio"])
            sems.append(c["moe"]["frac_sem_expert"])
        if b["alcancou"] and c["alcancou"]:
            razoes_t.append(c["tempo_ate_alvo_s"]
                            / b["tempo_ate_alvo_s"])
            razoes_b.append(c["bytes_ate_alvo"]
                            / b["bytes_ate_alvo"])
            ganhos_thr.append(
                (c["bytes_ate_alvo"] / c["tempo_ate_alvo_s"])
                / (b["bytes_ate_alvo"] / b["tempo_ate_alvo_s"]))
            vitorias += c["tempo_ate_alvo_s"] < b["tempo_ate_alvo_s"]
        elif c["alcancou"]:
            vitorias += 1
    return {"braco": braco, "referencia": referencia,
            "validos": validos, "erros": erros,
            "alcancou_referencia": alc_ref,
            "alcancou_braco": alc_braco,
            "razao_tempo_mediana": _med(razoes_t),
            "razao_bytes_mediana": _med(razoes_b),
            "ganho_bytes_mediano":
                (1 / _med(razoes_b)) if razoes_b else None,
            "ganho_throughput_mediano": _med(ganhos_thr),
            "vitorias": vitorias, "vitorias_loss": vitorias_loss,
            "sup95_log_tempo": _sup95_log(razoes_t) if razoes_t else None,
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "overflow_mediano": _med(overflows),
            "cobertura_mediana": _med(coberturas),
            "carga_max_min_mediano": _med(cargas_mm),
            "experts_mortos_mediano": _med(mortos),
            "esp_por_token_mediano": _med(esps),
            "frac_sem_expert_mediana": _med(sems)}


def _guarda_moe_ok(comp):
    return (comp["overflow_mediano"] is not None
            and comp["overflow_mediano"] < 0.05
            and comp["carga_max_min_mediano"] is not None
            and comp["carga_max_min_mediano"] < 1.5
            and comp["experts_mortos_mediano"] == 0)


def _guarda_et_ok(comp):
    esp = comp["esp_por_token_mediano"]
    return (_guarda_moe_ok(comp)
            and esp is not None and 1.6 <= esp <= 2.4)


def veredito_primario(comp, guarda_ok):
    med, diff = comp["razao_tempo_mediana"], \
        comp["diff_loss_final_medio"]
    forte = (comp["validos"] == 12 and comp["erros"] == 0
             and comp["alcancou_referencia"] >= 10
             and comp["alcancou_braco"] >= 10
             and med is not None and med <= 0.95
             and comp["vitorias"] >= 9
             and comp["sup95_log_tempo"] is not None
             and comp["sup95_log_tempo"] < 0
             and diff is not None and diff <= 0.005
             and guarda_ok)
    if forte:
        return "avanca"
    if med is not None and diff is not None \
            and ((med <= 1.0 and diff <= -0.005)
                 or (med <= 0.97 and diff <= 0.005)) \
            and guarda_ok:
        return "sinal"
    if (med is not None and med >= 1.05) \
            or (diff is not None and diff >= 0.010) \
            or (not guarda_ok and med is not None and med >= 1.0):
        return "rejeita"
    return "inconclusivo"


def veredito_atribuicao(comp):
    med, diff = comp["razao_tempo_mediana"], \
        comp["diff_loss_final_medio"]
    if diff is not None and diff <= -0.005 \
            and comp["vitorias_loss"] >= 8:
        return "et_atribuido"
    if med is not None and med <= 0.95 and comp["vitorias"] >= 9 \
            and diff is not None and diff <= 0.005:
        return "et_atribuido"
    if (diff is not None and diff >= 0.010) \
            or (med is not None and med >= 1.05):
        return "et_pior"
    if diff is not None and abs(diff) < 0.005 \
            and med is not None and 0.97 <= med <= 1.03:
        return "et_neutro"
    return "inconclusivo"


def recomendacao(primario_et, atribuicao, primario_aux):
    if primario_et == "avanca" and atribuicao == "et_pior":
        return "preferir_moe_auxfree"
    if primario_et == "avanca":
        return "moe_et_candidato_pilha"
    if primario_aux == "avanca":
        return "moe_auxfree_candidato_pilha"
    if primario_et == "sinal" or primario_aux == "sinal":
        return "sinal_confirmacao_longa"
    return "sem_finalista"


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "MOE-ET-8192":
            continue
        pares[d["seed"]] = {r["condicao"]: r
                            for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    et = comparar(pares, ET, BASE)
    et["guarda_et_ok"] = _guarda_et_ok(et)
    et["veredito"] = veredito_primario(et, et["guarda_et_ok"])
    aux = comparar(pares, AUXFREE, BASE)
    aux["guarda_moe_ok"] = _guarda_moe_ok(aux)
    aux["veredito"] = veredito_primario(aux, aux["guarda_moe_ok"])
    atr = comparar(pares, ET, AUXFREE)
    atr["veredito"] = veredito_atribuicao(atr)
    print(json.dumps(
        {"primario_moe_et_vs_base": et,
         "moe_auxfree_vs_base": aux,
         "atribuicao_moe_et_vs_auxfree": atr,
         "recomendacao": recomendacao(et["veredito"],
                                      atr["veredito"],
                                      aux["veredito"]),
         "determinismo_ok": determinismo_ok,
         "divergencia_reavaliacao_max": div_max}, indent=1))


if __name__ == "__main__":
    main()
