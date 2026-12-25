"""Gates confirmacao LARGO vs BASE_ISO BPE8192.

Horizonte 4x screening (seq9600/1200 passos), alvo1,74,
seeds6500-6511. Primario pre-declarado LARGO_004 promove so
com: 12/12 validos, zero erros, alvo>=10/12 nos dois, razao
mediana tempo-ate-alvo<=0,85, >=10/12 vitorias, sup95(log
tempo)<0, razao mediana bytes-ate-alvo<=0,90, diff loss
final<=-0,020. Sinal: tempo<=0,95 e diff<=0 sem fechar forte.
Rejeita confirmacao: tempo>=0,97 ou diff>=0.
LARGO_0028/0056 sao diagnostico de robustez LR: mesmo gate
forte neles = "sinal_lr_fresco" (confirmar em seeds novas),
nunca promocao por selecao nestes seeds. Robustez: os 3 LR
com tempo<=0,90 e diff<0 = lr_robusto. Censura: razao so com
alvo nos dois; alvo so no braco=vitoria+limite superior.
"""
import glob, json, math, statistics

SEEDS = list(range(6500, 6512))
BASE = "BASE_ISO"
BRACOS = ["LARGO_0028", "LARGO_004", "LARGO_0056"]
PRIMARIO = "LARGO_004"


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
    razoes_t, razoes_b, limites_sup = [], [], []
    vitorias, alc_b, alc_c = 0, 0, 0
    diffs, erros, validos = [], 0, 0
    for seed in SEEDS:
        r = pares.get(seed, {})
        b, c = r.get(BASE), r.get(braco)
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
            vitorias += c["tempo_ate_alvo_s"] < b["tempo_ate_alvo_s"]
        elif c["alcancou"]:
            vitorias += 1
            limites_sup.append(c["tempo_ate_alvo_s"]
                               / b["tempo_treino_s"])
    med = lambda xs: statistics.median(xs) if xs else None
    return {"braco": braco, "validos": validos, "erros": erros,
            "alcancou_base": alc_b, "alcancou_braco": alc_c,
            "razao_tempo_mediana": med(razoes_t),
            "razao_bytes_mediana": med(razoes_b),
            "limite_superior_razao_censura": med(limites_sup),
            "vitorias": vitorias,
            "sup95_log_tempo": _sup95_log(razoes_t) if razoes_t else None,
            "diff_loss_final_medio":
                sum(diffs) / len(diffs) if diffs else None,
            "diffs_loss": [round(d, 4) for d in diffs]}


def _forte(c):
    return (c["validos"] == 12 and c["erros"] == 0
            and c["alcancou_base"] >= 10 and c["alcancou_braco"] >= 10
            and c["razao_tempo_mediana"] is not None
            and c["razao_tempo_mediana"] <= 0.85
            and c["vitorias"] >= 10
            and c["sup95_log_tempo"] is not None
            and c["sup95_log_tempo"] < 0
            and c["razao_bytes_mediana"] is not None
            and c["razao_bytes_mediana"] <= 0.90
            and c["diff_loss_final_medio"] is not None
            and c["diff_loss_final_medio"] <= -0.020)


def veredito_braco(c):
    if _forte(c):
        return "promove" if c["braco"] == PRIMARIO \
            else "sinal_lr_fresco"
    med, diff = c["razao_tempo_mediana"], c["diff_loss_final_medio"]
    if med is not None and diff is not None \
            and med <= 0.95 and diff <= 0:
        return "sinal"
    if (med is not None and med >= 0.97) \
            or (diff is not None and diff >= 0):
        return "rejeita"
    return "inconclusivo"


def main():
    pares, determinismo_ok, div_max = {}, True, 0.0
    for path in glob.glob("resultados/**/*.json", recursive=True):
        try:
            d = json.loads(open(path).read())
        except Exception:
            continue
        if d.get("experimento") != "LARGO-CONFIRMACAO-8192":
            continue
        pares[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
        for r in d["resultados"]:
            div = r.get("divergencia_reavaliacao")
            if div is not None:
                div_max = max(div_max, div)
                if div > 1e-4:
                    determinismo_ok = False
    comparacoes = []
    for braco in BRACOS:
        c = comparar(pares, braco)
        c["veredito"] = veredito_braco(c)
        comparacoes.append(c)
    primario = next(c for c in comparacoes
                    if c["braco"] == PRIMARIO)
    lr_robusto = all(
        c["razao_tempo_mediana"] is not None
        and c["razao_tempo_mediana"] <= 0.90
        and c["diff_loss_final_medio"] is not None
        and c["diff_loss_final_medio"] < 0
        for c in comparacoes)
    print(json.dumps({
        "comparacoes": comparacoes,
        "primario": PRIMARIO,
        "veredito_geral": primario["veredito"],
        "lr_robusto": lr_robusto,
        "determinismo_ok": determinismo_ok,
        "divergencia_reavaliacao_max": div_max}, indent=1))


if __name__ == "__main__":
    main()
