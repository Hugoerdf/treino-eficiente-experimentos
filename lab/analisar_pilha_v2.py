"""Gates pilha-v2 sobre BPE8192 ISO (decomposicao + interacao).

Cada peca vs BASE, mesmo job/seed, alvo loss/byte<=1,82:
  avanca  12/12 validos, zero erros, ambos alcancam >=10/12,
          razao mediana tempo-ate-alvo <=0,95, >=9/12 vitorias,
          sup95(log razao tempo)<0, diff loss final <=+0,005,
          e guardas da peca (abaixo).
  sinal   tempo<=1,0 e diff<=-0,005 (qualidade sem tempo), ou
          tempo<=0,97 sem fechar o forte.
  rejeita tempo>=1,05 ou diff>=+0,010.
  inconclusivo resto (inclui censura que impede razoes).

Guardas por peca:
  MOE_AUXFREE   overflow medio mediano <5% e carga max/min
                mediano <1,5 e experts mortos 0 na mediana.
  EXPERT_CHOICE cobertura mediana >=95% e mortos 0; overflow
                0 por construcao (verificado, nao assumido).
  BF16          so e avaliavel se dispatch ligou em >=10/12
                jobs; senao veredito dispatch_nao_ligou — e
                facto do runner, nao rejeicao da peca. Com
                dispatch ligado, avanca exige tempo<=0,90
                (o limiar do proprio dispatch) alem do geral.
  SCRATCH       sem guarda extra; custo de posicoes ja esta
                no relogio.

COMBO (MOE_AUXFREE+BF16): avanca_forte com tempo<=0,90,
>=10/12 vitorias, sup95<0, diff<=-0,005 e guardas MoE.
Interacao medida por seed (so seeds com os 4 bracos alcancando
e dispatch ligado no BF16 e no COMBO; exige >=8, senao
inconclusivo_interacao):
  I_tempo = ganho_combo / (ganho_moe * ganho_bf16),
  ganho = tempo_base/tempo_braco. I>=0,95 neutra/sinergia;
  0,85<=I<0,95 subaditiva; I<0,85 interferencia.
  I_loss = diff_combo - (diff_moe + diff_bf16):
  <=+0,005 neutra/sinergia; >+0,010 interferencia.
Decomposicao por braco: ganho_tempo = ganho_bytes x
ganho_bytes_por_segundo (identidade medida, medianas).
Determinismo: divergencia_reavaliacao>1e-4 marca
determinismo_ok=false (licao ancoras_ok=false).
Censura: par sem alvo nos dois nao entra nas razoes; alvo so
num braco conta vitoria/derrota, sem razao inventada.
"""
import glob, json, math, statistics

SEEDS = list(range(6100, 6112))
BASE = "BASE"
PECAS = ["SCRATCH", "MOE_AUXFREE", "EXPERT_CHOICE", "BF16"]
COMBO = "COMBO"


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


def comparar(pares, braco):
    razoes_t, razoes_b, ganhos_thr = [], [], []
    vitorias, alc_base, alc_braco = 0, 0, 0
    diffs, erros, validos = [], 0, 0
    dispatch_ligado = 0
    overflows, coberturas, cargas_mm, mortos = [], [], [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(BASE), r.get(braco)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        validos += 1
        diffs.append(c["loss_byte_final"] - b["loss_byte_final"])
        alc_base += bool(b["alcancou"])
        alc_braco += bool(c["alcancou"])
        dispatch_ligado += bool(c.get("usar_bf16"))
        if c.get("moe"):
            overflows.append(c["moe"]["overflow_medio"])
            coberturas.append(c["moe"]["cobertura_media"])
            cargas_mm.append(c["moe"]["carga_max_min"])
            mortos.append(c["moe"]["experts_mortos"])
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
    return {"braco": braco, "validos": validos, "erros": erros,
            "alcancou_base": alc_base, "alcancou_braco": alc_braco,
            "razao_tempo_mediana": _med(razoes_t),
            "razao_bytes_mediana": _med(razoes_b),
            "ganho_bytes_mediano":
                (1 / _med(razoes_b)) if razoes_b else None,
            "ganho_throughput_mediano": _med(ganhos_thr),
            "vitorias": vitorias,
            "sup95_log_tempo": _sup95_log(razoes_t) if razoes_t else None,
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs],
            "dispatch_ligado": dispatch_ligado,
            "overflow_mediano": _med(overflows),
            "cobertura_mediana": _med(coberturas),
            "carga_max_min_mediano": _med(cargas_mm),
            "experts_mortos_mediano": _med(mortos)}


def _guarda_ok(comp):
    braco = comp["braco"]
    if braco in ("MOE_AUXFREE", COMBO):
        return (comp["overflow_mediano"] is not None
                and comp["overflow_mediano"] < 0.05
                and comp["carga_max_min_mediano"] is not None
                and comp["carga_max_min_mediano"] < 1.5
                and comp["experts_mortos_mediano"] == 0)
    if braco == "EXPERT_CHOICE":
        return (comp["cobertura_mediana"] is not None
                and comp["cobertura_mediana"] >= 0.95
                and comp["experts_mortos_mediano"] == 0
                and comp["overflow_mediano"] == 0.0)
    return True


def veredito_peca(comp):
    braco = comp["braco"]
    if braco == "BF16" and comp["dispatch_ligado"] < 10:
        return "dispatch_nao_ligou"
    med, diff = comp["razao_tempo_mediana"], \
        comp["diff_loss_final_medio"]
    limiar = 0.90 if braco == "BF16" else 0.95
    forte = (comp["validos"] == 12 and comp["erros"] == 0
             and comp["alcancou_base"] >= 10
             and comp["alcancou_braco"] >= 10
             and med is not None and med <= limiar
             and comp["vitorias"] >= 9
             and comp["sup95_log_tempo"] is not None
             and comp["sup95_log_tempo"] < 0
             and diff is not None and diff <= 0.005
             and _guarda_ok(comp))
    if forte:
        return "avanca"
    if med is not None and diff is not None \
            and ((med <= 1.0 and diff <= -0.005) or med <= 0.97) \
            and _guarda_ok(comp):
        return "sinal"
    if (med is not None and med >= 1.05) \
            or (diff is not None and diff >= 0.010):
        return "rejeita"
    return "inconclusivo"


def veredito_combo(comp):
    med, diff = comp["razao_tempo_mediana"], \
        comp["diff_loss_final_medio"]
    forte = (comp["validos"] == 12 and comp["erros"] == 0
             and comp["alcancou_base"] >= 10
             and comp["alcancou_braco"] >= 10
             and med is not None and med <= 0.90
             and comp["vitorias"] >= 10
             and comp["sup95_log_tempo"] is not None
             and comp["sup95_log_tempo"] < 0
             and diff is not None and diff <= -0.005
             and _guarda_ok(comp))
    if forte:
        return "avanca_forte"
    return veredito_peca(comp)


def interacao(pares):
    """Interacao COMBO vs MOE_AUXFREE x BF16, medida por seed."""
    i_tempos, i_losses = [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        b = r.get(BASE)
        m, f, c = r.get("MOE_AUXFREE"), r.get("BF16"), r.get(COMBO)
        if not all(x and "erro" not in x for x in (b, m, f, c)):
            continue
        if not (f.get("usar_bf16") and c.get("usar_bf16")):
            continue
        if not all(x["alcancou"] for x in (b, m, f, c)):
            continue
        ganho = lambda x: b["tempo_ate_alvo_s"] / x["tempo_ate_alvo_s"]
        i_tempos.append(ganho(c) / (ganho(m) * ganho(f)))
        diff = lambda x: x["loss_byte_final"] - b["loss_byte_final"]
        i_losses.append(diff(c) - (diff(m) + diff(f)))
    if len(i_tempos) < 8:
        return {"n_seeds": len(i_tempos),
                "veredito": "inconclusivo_interacao",
                "i_tempo_mediano": _med(i_tempos),
                "i_loss_medio":
                    sum(i_losses) / len(i_losses) if i_losses else None}
    i_t = _med(i_tempos)
    i_l = sum(i_losses) / len(i_losses)
    if i_t < 0.85 or i_l > 0.010:
        v = "interferencia"
    elif i_t < 0.95:
        v = "subaditiva"
    else:
        v = "neutra_ou_sinergia"
    return {"n_seeds": len(i_tempos), "veredito": v,
            "i_tempo_mediano": i_t, "i_loss_medio": i_l,
            "i_tempos": [round(x, 4) for x in i_tempos]}


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "PILHA-V2-8192":
            continue
        pares[d["seed"]] = {r["condicao"]: r
                            for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    pecas = {}
    for braco in PECAS:
        comp = comparar(pares, braco)
        comp["veredito"] = veredito_peca(comp)
        pecas[braco] = comp
    combo = comparar(pares, COMBO)
    combo["veredito"] = veredito_combo(combo)
    print(json.dumps(
        {"pecas": pecas, "combo": combo,
         "interacao": interacao(pares),
         "determinismo_ok": determinismo_ok,
         "divergencia_reavaliacao_max": div_max}, indent=1))


if __name__ == "__main__":
    main()
