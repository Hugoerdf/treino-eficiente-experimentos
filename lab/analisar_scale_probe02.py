"""Analise SCALE-PROBE-02: gates pre-registados (ver RELATORIO.md).

Le resultados/**/scale_probe02.json (jobs par A/B por seed), pareia
por seed e emite tabela + veredito. Sem torch.
"""
import glob, json, math, statistics, sys
from pathlib import Path


def carregar(padrao="resultados/**/scale_probe02.json"):
    por_seed = {}
    for caminho in sorted(glob.glob(padrao, recursive=True)):
        dados = json.loads(Path(caminho).read_text())
        for r in dados["resultados"]:
            por_seed.setdefault(r["seed"], {})[r["condicao"]] = r
    return por_seed


def diffs(por_seed, a, b, campo):
    """loss(a)-loss(b) por seed; campo 'final' ou checkpoint str."""
    saida = []
    for seed in sorted(por_seed):
        braco = por_seed[seed]
        if a not in braco or b not in braco:
            continue
        if campo == "final":
            saida.append(braco[a]["loss_final_cooldown"]
                         - braco[b]["loss_final_cooldown"])
        else:
            saida.append(braco[a]["loss_checkpoints_tronco"][campo]
                         - braco[b]["loss_checkpoints_tronco"][campo])
    return saida


def resumo(valores):
    if not valores:
        return {"n": 0}
    media = statistics.mean(valores)
    desvio = statistics.stdev(valores) if len(valores) > 1 else 0.0
    return {"n": len(valores), "media": round(media, 4),
            "desvio": round(desvio, 4),
            "vitorias": sum(1 for v in valores if v < 0),
            "por_seed": [round(v, 4) for v in valores]}


def analisar(por_seed):
    seeds = sorted(por_seed)
    completas = [s for s in seeds
                 if {"E4C", "E64C", "G128", "DENSO-A"}
                 <= set(por_seed[s])]
    d_final = diffs(por_seed, "E64C", "E4C", "final")
    d_225 = diffs(por_seed, "E64C", "E4C", "225")
    d_450 = diffs(por_seed, "E64C", "E4C", "450")
    d_900 = diffs(por_seed, "E64C", "E4C", "900")
    d_gran = diffs(por_seed, "G128", "E64C", "final")
    d_denso = diffs(por_seed, "E4C", "DENSO-A", "final")
    melhoria = [b - a for a, b in zip(d_225, d_900)]  # <0: inclina
    razoes_tempo = []
    overflow, mortos = [], []
    for s in completas:
        e4, e64 = por_seed[s]["E4C"], por_seed[s]["E64C"]
        razoes_tempo.append(
            (e64["tempo_tronco_s"] / e64["tokens_tronco"])
            / (e4["tempo_tronco_s"] / e4["tokens_tronco"]))
        overflow.append(e64["routing"]["overflow_medio_tronco"])
        mortos.append(e64["routing"]["experts_mortos_frac"])
    tempo_geo = math.exp(statistics.mean(
        math.log(r) for r in razoes_tempo)) if razoes_tempo else None
    r_final, r_melhoria = resumo(d_final), resumo(melhoria)
    r_gran = resumo(d_gran)
    tabela = {
        "seeds_completas": completas,
        "diff_E64C_E4C_final": r_final,
        "diff_E64C_E4C_ckpt225": resumo(d_225),
        "diff_E64C_E4C_ckpt450": resumo(d_450),
        "diff_E64C_E4C_ckpt900": resumo(d_900),
        "melhoria_horizonte_900_menos_225": r_melhoria,
        "inclinacao_final_por_duplicacao": (
            round(r_final["media"] / 2.92, 4) if r_final["n"] else None),
        "diff_G128_E64C_final": r_gran,
        "diff_E4C_DENSOA_final": resumo(d_denso),
        "tempo_token_razao_geo_E64C_E4C": (
            round(tempo_geo, 4) if tempo_geo else None),
        "overflow_E64C_medio": (
            round(statistics.mean(overflow), 4) if overflow else None),
        "mortos_E64C_medio": (
            round(statistics.mean(mortos), 4) if mortos else None),
    }
    if len(completas) < 8:
        veredito = "incompleto"
    elif (r_final["media"] <= -0.010 and r_final["vitorias"] >= 6
          and tabela["overflow_E64C_medio"] < 0.02
          and tabela["mortos_E64C_medio"] < 0.10
          and tempo_geo <= 1.30):
        veredito = "avanca_escala_ativa"
    elif r_final["media"] >= 0.005 and r_melhoria["media"] >= -0.005:
        veredito = "rejeita_sem_inclinacao"
    elif r_melhoria["media"] <= -0.010:
        veredito = "sinal_horizonte_confirmar_longo"
    else:
        veredito = "inconclusivo"
    granularidade = (
        "granularidade_avanca"
        if len(completas) == 8 and r_gran["media"] <= -0.005
        and r_gran["vitorias"] >= 6 else "granularidade_sem_sinal")
    return {"tabela": tabela, "veredito": veredito,
            "granularidade": granularidade}


def main():
    padrao = sys.argv[1] if len(sys.argv) > 1 else \
        "resultados/**/scale_probe02.json"
    resultado = analisar(carregar(padrao))
    print(json.dumps(resultado, indent=1, ensure_ascii=False))
    Path("scale-probe02-resumo.json").write_text(
        json.dumps(resultado, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
