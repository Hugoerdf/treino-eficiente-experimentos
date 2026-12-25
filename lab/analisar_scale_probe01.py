"""Analise SCALE-PROBE-01: gate pre-registado no manifesto.

Primario: inclinacao qualidade vs P_total a P_ativo ~fixo:
diff = loss(E64) - loss(E4) pareado por seed; E16 como ponto medio
(monotonia registada, nao exigida pelo gate).
"""
import glob, json, math
from pathlib import Path


def gate(resultados):
    """resultados: {seed: {condicao: registo}} -> veredito."""
    seeds = sorted(resultados)
    diffs, diffs16, razoes = [], [], []
    for s in seeds:
        r = resultados[s]
        if not {"E4", "E16", "E64"} <= set(r):
            return {"veredito": "incompleto", "seed": s}
        diffs.append(r["E64"]["loss_validacao"] - r["E4"]["loss_validacao"])
        diffs16.append(r["E16"]["loss_validacao"] - r["E4"]["loss_validacao"])
        razoes.append(r["E64"]["tempo_treino_s"] / r["E4"]["tempo_treino_s"])
    n = len(diffs)
    media = sum(diffs) / n
    vitorias = sum(1 for d in diffs if d < 0)
    razao = math.exp(sum(math.log(x) for x in razoes) / n)
    overflow = sum(resultados[s]["E64"]["routing"]["overflow_medio"]
                   for s in seeds) / n
    mortos = sum(resultados[s]["E64"]["routing"]["experts_mortos_frac"]
                 for s in seeds) / n
    # inclinacao por duplicacao de P_total (E4->E64 = log2(7,61) ~2,93)
    inclinacao = media / math.log2(163_183_872 / 21_441_792)
    if (n == 12 and media <= -0.010 and vitorias >= 8 and razao <= 1.25
            and overflow < 0.05 and mortos < 0.25):
        veredito = "avanca_escala_ativa"
    elif media >= 0.005:
        veredito = "rejeita_sem_inclinacao"
    else:
        veredito = "inconclusivo"
    return {"n": n, "diff_medio_E64_E4": round(media, 6),
            "diff_medio_E16_E4": round(sum(diffs16) / n, 6),
            "inclinacao_por_duplicacao": round(inclinacao, 6),
            "vitorias": vitorias, "tempo_razao_geo": round(razao, 4),
            "overflow_E64": round(overflow, 4),
            "mortos_E64": round(mortos, 4),
            "diffs": [round(d, 4) for d in diffs], "veredito": veredito}


def main():
    resultados = {}
    for caminho in sorted(glob.glob("resultados/**/scale_probe01.json",
                                    recursive=True)):
        dados = json.loads(Path(caminho).read_text())
        resultados[dados["seed"]] = {r["condicao"]: r
                                     for r in dados["resultados"]}
    print(json.dumps(gate(resultados), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
