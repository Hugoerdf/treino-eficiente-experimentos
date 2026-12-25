"""Gates G128 vs BASE_ISO (BPE8192-ISO) e vs E4C.

Promove G128 a peca da pilha so com TUDO:
- 12/12 pares validos, zero erros nos 3 bracos;
- overflow medio G128 < 0,02 e mortos < 0,10 (gate duro: sem
  isto o ativo declarado nao foi entregue — licao E64);
- vs BASE_ISO: ambos alcancam alvo >=10/12, razao mediana
  tempo-ate-alvo <=0,90, >=9/12 vitorias, sup95(log tempo)<0,
  razao bytes <=0,97, diff loss final medio <=-0,010;
- vs E4C (granularidade isolada, iso-ativo): diff loss medio
  <=-0,005, >=8/12 vitorias de loss, razao tempo-ate-alvo
  mediana <=1,10 (dispatch nao pode comer o ganho).
Sinal: vs base tempo <=1,0 e diff <=-0,005, overflow ok, sem
fechar o forte. Rejeita: diff vs base >=0, ou tempo >=1,10, ou
G128 pior que E4C em diff (granularidade nao paga).
Overflow >=0,02 ou mortos >=0,10: bloqueado_routing (nao promove
nem rejeita a ideia; corrige capacidade/bias e repete).
Censura: razoes so com alvo nos dois; alvo so num lado conta
vitoria/derrota sem razao inventada.
"""
import glob, json, math, statistics

SEEDS = list(range(6300, 6312))


def _sup95_log(razoes):
    logs = [math.log(r) for r in razoes]
    n = len(logs)
    if n < 2:
        return None
    media = sum(logs) / n
    sd = math.sqrt(sum((x - media) ** 2 for x in logs) / (n - 1))
    t95 = {9: 1.833, 10: 1.812, 11: 1.796}.get(n - 1, 1.645)
    return media + t95 * sd / math.sqrt(n)


def comparar(pares, braco, controlo):
    razoes_t, razoes_b, diffs = [], [], []
    vitorias_tempo, vitorias_loss = 0, 0
    alc_b, alc_c, validos, erros = 0, 0, 0, 0
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(controlo), r.get(braco)
        if not b or not c or "erro" in b or "erro" in c:
            erros += 1
            continue
        validos += 1
        diff = c["loss_byte_final"] - b["loss_byte_final"]
        diffs.append(diff)
        vitorias_loss += diff < 0
        alc_b += bool(b["alcancou"])
        alc_c += bool(c["alcancou"])
        if b["alcancou"] and c["alcancou"]:
            razoes_t.append(c["tempo_ate_alvo_s"]
                            / b["tempo_ate_alvo_s"])
            razoes_b.append(c["bytes_ate_alvo"] / b["bytes_ate_alvo"])
            vitorias_tempo += c["tempo_ate_alvo_s"] \
                < b["tempo_ate_alvo_s"]
        elif c["alcancou"]:
            vitorias_tempo += 1
    med = lambda xs: statistics.median(xs) if xs else None
    return {"braco": braco, "controlo": controlo,
            "validos": validos, "erros": erros,
            "alcancou_controlo": alc_b, "alcancou_braco": alc_c,
            "razao_tempo_mediana": med(razoes_t),
            "razao_bytes_mediana": med(razoes_b),
            "vitorias_tempo": vitorias_tempo,
            "vitorias_loss": vitorias_loss,
            "sup95_log_tempo": _sup95_log(razoes_t) if razoes_t else None,
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs]}


def routing_resumo(pares, braco):
    ovs, mortos = [], []
    for seed in SEEDS:
        r = pares.get(seed, {}).get(braco, {})
        if "routing" in r:
            ovs.append(r["routing"]["overflow_medio"])
            mortos.append(r["routing"]["experts_mortos_frac"])
    if not ovs:
        return {"overflow_medio": None, "overflow_max_seed": None,
                "mortos_max": None, "n": 0}
    return {"overflow_medio": sum(ovs) / len(ovs),
            "overflow_max_seed": max(ovs),
            "mortos_max": max(mortos), "n": len(ovs)}


def veredito(vs_base, vs_e4c, routing_g128):
    if vs_base["validos"] < 12 or vs_e4c["validos"] < 12:
        return "incompleto"
    ov, mortos = routing_g128["overflow_medio"], routing_g128["mortos_max"]
    if ov is None or ov >= 0.02 or mortos >= 0.10:
        return "bloqueado_routing"
    forte = (vs_base["erros"] == 0
             and vs_base["alcancou_controlo"] >= 10
             and vs_base["alcancou_braco"] >= 10
             and vs_base["razao_tempo_mediana"] is not None
             and vs_base["razao_tempo_mediana"] <= 0.90
             and vs_base["vitorias_tempo"] >= 9
             and vs_base["sup95_log_tempo"] is not None
             and vs_base["sup95_log_tempo"] < 0
             and vs_base["razao_bytes_mediana"] is not None
             and vs_base["razao_bytes_mediana"] <= 0.97
             and vs_base["diff_loss_final_medio"] <= -0.010
             and vs_e4c["diff_loss_final_medio"] <= -0.005
             and vs_e4c["vitorias_loss"] >= 8
             and vs_e4c["razao_tempo_mediana"] is not None
             and vs_e4c["razao_tempo_mediana"] <= 1.10)
    if forte:
        return "promove_g128"
    med, diff = (vs_base["razao_tempo_mediana"],
                 vs_base["diff_loss_final_medio"])
    if diff >= 0 or (med is not None and med >= 1.10) \
            or vs_e4c["diff_loss_final_medio"] > 0:
        return "rejeita_g128"
    if med is not None and med <= 1.0 and diff <= -0.005:
        return "sinal_g128_sem_promocao"
    return "inconclusivo"


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "G128-CONFIRMACAO-8192ISO":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    vs_base = comparar(pares, "G128", "BASE_ISO")
    vs_e4c = comparar(pares, "G128", "E4C")
    e4c_vs_base = comparar(pares, "E4C", "BASE_ISO")
    routing = {"G128": routing_resumo(pares, "G128"),
               "E4C": routing_resumo(pares, "E4C")}
    print(json.dumps({"g128_vs_base_iso": vs_base,
                      "g128_vs_e4c": vs_e4c,
                      "e4c_vs_base_iso": e4c_vs_base,
                      "routing": routing,
                      "veredito": veredito(vs_base, vs_e4c,
                                           routing["G128"]),
                      "determinismo_ok": determinismo_ok,
                      "divergencia_reavaliacao_max": div_max},
                     indent=1))


if __name__ == "__main__":
    main()
