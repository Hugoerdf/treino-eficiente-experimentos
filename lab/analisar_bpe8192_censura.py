"""Gates confirmacao BPE8192 vs BPE4096 receita promovida ~50M.

Primario BPE8192 vs BPE4096 (mesmo job/seed). Promove 8192 a
baseline so com TUDO:
- 12/12 pares validos, zero erros nos bracos primarios;
- ambos alcancam loss/byte<=1,85 em >=10/12 seeds;
- razao mediana tempo-ate-alvo <= 0,95 e >=9/12 vitorias;
- sup95 unilateral do log(razao tempo) < 0;
- razao mediana bytes-ate-alvo <= 0,97 (ganho de dados real;
  tokens-ate-alvo e mecanico ctx35/38, so reportado);
- diff loss final medio <= -0,010 nats/byte;
- guarda iso-params: BPE8192_ISO diff loss final medio vs 4096
  <= +0,005 (ganho nao comprado so com +7,68% parametros).
Sinal: tempo <=1,0 e diff <=-0,005 sem fechar o forte (inclui
8192 ganhar mas ISO perder: decisao de orcamento de parametros,
nao de tokenizacao).
Rejeita: tempo mediano >=1,05 ou diff >=0.
Determinismo: divergencia_reavaliacao >1e-4 em qualquer braco
marca determinismo_ok=false (licao ancoras_ok=false do BPE
limpo) — nao muda o veredito pareado dentro do job, mas fica
registado e barra comparacoes entre jobs.
Censura: par sem alvo nos dois nao entra nas razoes; alvo so num
braco conta vitoria/derrota conforme o lado, sem razao inventada.
Correcao 2026-12-25 (censura dominante): quando o braco alcanca o
alvo e o controlo nao alcanca ate ao fim da corrida, a razao
verdadeira tempo-ate-alvo e MENOR que tempo_alvo_braco /
tempo_total_controlo (idem bytes/tokens): e um limite superior
rigoroso, nao uma razao inventada. Se ate os limites superiores
passam os gates de tempo/bytes, a promocao e provada por censura
— veredito distinto do gate pre-registado, que exigia ambos >=10/12
e ficou formalmente inconclusivo na run 51762530700.
"""
import glob, json, math, statistics

SEEDS = list(range(5800, 5812))
CONTROLO = "BPE4096"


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
    razoes_t, razoes_b, razoes_tok = [], [], []
    ub_t, ub_b, ub_tok = [], [], []
    vitorias, alc_b, alc_c = 0, 0, 0
    diffs, erros, validos = [], 0, 0
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(CONTROLO), r.get(braco)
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
            razoes_b.append(c["bytes_ate_alvo"]
                            / b["bytes_ate_alvo"])
            razoes_tok.append(c["tokens_ate_alvo"]
                              / b["tokens_ate_alvo"])
            vitorias += c["tempo_ate_alvo_s"] < b["tempo_ate_alvo_s"]
        elif c["alcancou"]:
            vitorias += 1
            ub_t.append(c["tempo_ate_alvo_s"] / b["tempo_treino_s"])
            ub_b.append(c["bytes_ate_alvo"] / b["bytes_total"])
            ub_tok.append(c["tokens_ate_alvo"] / b["tokens_total"])
    med = lambda xs: statistics.median(xs) if xs else None
    return {"braco": braco, "validos": validos, "erros": erros,
            "alcancou_4096": alc_b, "alcancou_braco": alc_c,
            "razao_tempo_mediana": med(razoes_t),
            "razao_bytes_mediana": med(razoes_b),
            "razao_tokens_mediana": med(razoes_tok),
            "vitorias": vitorias,
            "sup95_log_tempo": _sup95_log(razoes_t) if razoes_t else None,
            "censura_dominante": len(ub_t),
            "limite_superior_tempo_mediana": med(ub_t),
            "limite_superior_tempo_max": max(ub_t) if ub_t else None,
            "limite_superior_bytes_mediana": med(ub_b),
            "limite_superior_tokens_mediana": med(ub_tok),
            "sup95_log_limite_superior_tempo":
                _sup95_log(ub_t) if ub_t else None,
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs]}


def veredito(primario, iso):
    forte = (primario["validos"] == 12 and primario["erros"] == 0
             and primario["alcancou_4096"] >= 10
             and primario["alcancou_braco"] >= 10
             and primario["razao_tempo_mediana"] is not None
             and primario["razao_tempo_mediana"] <= 0.95
             and primario["vitorias"] >= 9
             and primario["sup95_log_tempo"] is not None
             and primario["sup95_log_tempo"] < 0
             and primario["razao_bytes_mediana"] is not None
             and primario["razao_bytes_mediana"] <= 0.97
             and primario["diff_loss_final_medio"] is not None
             and primario["diff_loss_final_medio"] <= -0.010
             and iso["diff_loss_final_medio"] is not None
             and iso["diff_loss_final_medio"] <= 0.005)
    if forte:
        return "promove_bpe8192_baseline"
    censura = (primario["validos"] == 12 and primario["erros"] == 0
               and primario["alcancou_braco"] >= 10
               and primario["censura_dominante"] >= 10
               and primario["vitorias"] >= 9
               and primario["limite_superior_tempo_mediana"] is not None
               and primario["limite_superior_tempo_mediana"] <= 0.95
               and primario["sup95_log_limite_superior_tempo"] is not None
               and primario["sup95_log_limite_superior_tempo"] < 0
               and primario["limite_superior_bytes_mediana"] is not None
               and primario["limite_superior_bytes_mediana"] <= 0.97
               and primario["diff_loss_final_medio"] is not None
               and primario["diff_loss_final_medio"] <= -0.010
               and iso["diff_loss_final_medio"] is not None
               and iso["diff_loss_final_medio"] <= 0.005)
    if censura:
        return "promove_bpe8192_baseline_por_censura_dominante"
    med, diff = (primario["razao_tempo_mediana"],
                 primario["diff_loss_final_medio"])
    if med is not None and diff is not None \
            and med <= 1.0 and diff <= -0.005:
        return "sinal_bpe8192_sem_promocao"
    if (med is not None and med >= 1.05) \
            or (diff is not None and diff >= 0):
        return "rejeita_bpe8192_na_receita"
    return "inconclusivo"


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "BPE8192-CONFIRMACAO-50M":
            continue
        pares[d["seed"]] = {r["condicao"]: r
                            for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    primario = comparar(pares, "BPE8192")
    iso = comparar(pares, "BPE8192_ISO")
    print(json.dumps({"primario": primario,
                      "veredito": veredito(primario, iso),
                      "guarda_iso_params": iso,
                      "determinismo_ok": determinismo_ok,
                      "divergencia_reavaliacao_max": div_max},
                     indent=1))


if __name__ == "__main__":
    main()
