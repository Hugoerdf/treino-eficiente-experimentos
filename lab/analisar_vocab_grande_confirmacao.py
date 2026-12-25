"""Gates confirmacao vocabulario grande + interacao LARGO.

Comparacoes pareadas mesmo job/seed, alvo primario1,74:
ISO_12288/16384/24576/32768 vs ISO_8192 e
LARGO_12288/16384/24576 vs LARGO_8192. LARGO_32768 nao existe:
inviavel iso-params, declarado no desenho.

Promove (por geometria) so com tudo: 12/12 validos, zero erros,
candidato e baseline alcancam >=10/12, censura esquerda <=2,
>=10 razoes exatas, tempo mediano <=0,85, >=10/12 vitorias tempo,
sup95(log tempo)<0, bytes mediano <=0,87, diff loss <=-0,020,
>=9/12 vitorias loss, params <=0,2% da baseline da geometria.
Censura rigorosa: candidato alcanca/baseline nao = vitoria +
limite superior registado, nunca razao inventada nem promocao
so por censura (gate exige >=10 exatas). Baseline alcanca/
candidato nao = derrota sem razao. Nenhum = sem vitoria/razao.
Sinal: tempo/limite <=0,95 e diff<=-0,005 sem fechar forte.
Rejeita: diff>=0, tempo>=1,0 ou alcanca <=baseline-3.

Interacao por vocab<=24576: razao-de-razoes tempo
(LARGO_vocab/LARGO_8192)/(ISO_vocab/ISO_8192) mediana pareada e
diff-de-diffs loss. confirma_interacao: promove nas duas
geometrias e razao-de-razoes <=1,10. Se ISO promove e LARGO
nao, ganho e dependente da geometria, nao empilha as cegas.
Vencedor ISO = menor tempo mediano entre promovidos ISO.
Determinismo: divergencia_reavaliacao>1e-4 marca false.
"""
import glob, json, math, statistics

SEEDS = list(range(6900, 6912))
BASES = {"ISO": "ISO_8192", "LARGO": "LARGO_8192"}
CANDIDATOS = {
    "ISO": ["ISO_12288", "ISO_16384", "ISO_24576", "ISO_32768"],
    "LARGO": ["LARGO_12288", "LARGO_16384", "LARGO_24576"],
}
PARAMS_BASE = {"ISO": 54_590_081, "LARGO": 54_575_941}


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
    geo = braco.split("_")[0]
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
    return {"braco": braco, "base": base, "geometria": geo,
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
                abs(params[0] - PARAMS_BASE[geo]) / PARAMS_BASE[geo]
                if params and params[0] else None)}


def veredito_candidato(c):
    forte = (c["validos"] == 12 and c["erros"] == 0
             and c["alcancou_braco"] >= 10
             and c["alcancou_baseline"] >= 10
             and c["censura_esquerda_pares"] <= 2
             and c["n_razoes_tempo_exatas"] >= 10
             and c["razao_tempo_mediana_exata"] is not None
             and c["razao_tempo_mediana_exata"] <= 0.85
             and c["vitorias_tempo"] >= 10
             and c["sup95_log_tempo_exato"] is not None
             and c["sup95_log_tempo_exato"] < 0
             and c["razao_bytes_mediana_exata"] is not None
             and c["razao_bytes_mediana_exata"] <= 0.87
             and c["diff_loss_final_medio"] is not None
             and c["diff_loss_final_medio"] <= -0.020
             and c["vitorias_loss"] >= 9
             and c["params_desvio_frac"] is not None
             and c["params_desvio_frac"] <= 0.002)
    if forte:
        return "promove"
    med = c["limite_tempo_mediano"]
    diff = c["diff_loss_final_medio"]
    if med is not None and diff is not None and med <= 0.95 \
            and diff <= -0.005:
        return "sinal_sem_promocao"
    if (diff is not None and diff >= 0) \
            or (med is not None and med >= 1.0) \
            or c["alcancou_braco"] <= c["alcancou_baseline"] - 3:
        return "rejeita_na_receita"
    return "inconclusivo"


def interacao(pares, vocab):
    """Razao-de-razoes tempo e diff-de-diffs loss, pareados."""
    razoes, diffs = [], []
    for seed in SEEDS:
        r = pares.get(seed, {})
        ib, ic = r.get("ISO_8192"), r.get(f"ISO_{vocab}")
        lb, lc = r.get("LARGO_8192"), r.get(f"LARGO_{vocab}")
        if not all(x and "erro" not in x for x in (ib, ic, lb, lc)):
            continue
        diffs.append((lc["loss_byte_final"] - lb["loss_byte_final"])
                     - (ic["loss_byte_final"] - ib["loss_byte_final"]))
        if all(x["alcancou"] and not x.get("censura_esquerda")
               for x in (ib, ic, lb, lc)):
            razoes.append(
                (lc["tempo_ate_alvo_s"] / lb["tempo_ate_alvo_s"])
                / (ic["tempo_ate_alvo_s"] / ib["tempo_ate_alvo_s"]))
    med = lambda xs: statistics.median(xs) if xs else None
    return {"vocab": vocab, "n_razoes": len(razoes),
            "razao_de_razoes_tempo_mediana": med(razoes),
            "diff_de_diffs_loss_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "n_diffs": len(diffs)}


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "VOCAB-GRANDE-CONFIRMACAO":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    comparacoes, vereditos = {}, {}
    for geo, candidatos in CANDIDATOS.items():
        for braco in candidatos:
            c = comparar(pares, BASES[geo], braco)
            comparacoes[braco] = c
            vereditos[braco] = veredito_candidato(c)
    interacoes = {}
    for vocab in (12288, 16384, 24576):
        inter = interacao(pares, vocab)
        iso_ok = vereditos[f"ISO_{vocab}"] == "promove"
        largo_ok = vereditos[f"LARGO_{vocab}"] == "promove"
        rr = inter["razao_de_razoes_tempo_mediana"]
        if iso_ok and largo_ok and rr is not None and rr <= 1.10:
            inter["veredito"] = "confirma_interacao"
        elif iso_ok and not largo_ok:
            inter["veredito"] = "depende_geometria"
        elif largo_ok and not iso_ok:
            inter["veredito"] = "so_largo"
        else:
            inter["veredito"] = "sem_promocao_conjunta"
        interacoes[str(vocab)] = inter
    promovidos_iso = [b for b in CANDIDATOS["ISO"]
                      if vereditos[b] == "promove"]
    vencedor = min(
        promovidos_iso,
        key=lambda b: comparacoes[b]["razao_tempo_mediana_exata"],
        default=None)
    geral = (f"promove_{vencedor}" if vencedor else
             "sinal_sem_promocao" if "sinal_sem_promocao"
             in vereditos.values() else
             "rejeita_todos" if all(v == "rejeita_na_receita"
                                    for v in vereditos.values())
             else "inconclusivo")
    print(json.dumps({"comparacoes": comparacoes,
                      "vereditos": vereditos,
                      "interacoes_largo": interacoes,
                      "veredito_geral": geral,
                      "vencedor_iso": vencedor,
                      "determinismo_ok": determinismo_ok,
                      "divergencia_reavaliacao_max": div_max},
                     indent=1))


if __name__ == "__main__":
    main()
