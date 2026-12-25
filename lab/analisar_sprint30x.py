"""Analise Sprint 30x honesto: tiers 30x/10x/3x contra BASE_FORTE.

Claim so com mediana pareada do ganho de tempo-ate-qualidade
>= tier, vitorias suficientes, os dois bracos alcancando o alvo
e loss final da PILHA nao pior que BASE+0,005. Censura em
qualquer braco primario => sem claim, limite inferior apenas.
REF_BYTE e diagnostico rotulado, nunca o claim.
"""
import glob, json, statistics
from pathlib import Path

import sprint30x as s30


def _mediana(v):
    return statistics.median(v) if v else None


def avaliar(pares, variante):
    """pares: lista de (base, pilha) por seed, dicts de resultado."""
    n = len(pares)
    min_vitorias = 7 if variante == "curta" else 10
    ganhos, decomp, vitorias, ambos = [], [], 0, 0
    for base, pilha in pares:
        d = s30.decomposicao(base, pilha)
        if d is None:
            continue
        ambos += 1
        ganhos.append(d["ganho_tempo"])
        decomp.append(d)
        if d["ganho_tempo"] > 1.0:
            vitorias += 1
    mediana = _mediana(ganhos)
    loss_ok = all(p["loss_byte_final"] <= b["loss_byte_final"] + 0.005
                  for b, p in pares
                  if "loss_byte_final" in b and "loss_byte_final" in p)
    tier = None
    if (mediana is not None and ambos >= min_vitorias
            and vitorias >= min_vitorias and loss_ok):
        for t in s30.TIERS:
            if mediana >= t:
                tier = t
                break
    return {"n_seeds": n, "ambos_alcancaram": ambos,
            "vitorias": vitorias, "min_vitorias": min_vitorias,
            "ganho_tempo_mediana": (round(mediana, 4)
                                    if mediana is not None else None),
            "ganhos_tempo": [round(g, 4) for g in ganhos],
            "ganho_bytes_mediana": _mediana(
                [d["ganho_bytes_necessarios"] for d in decomp]),
            "ganho_throughput_mediana": _mediana(
                [d["ganho_bytes_por_segundo"] for d in decomp]),
            "loss_final_ok": loss_ok,
            "tier_claim": tier,
            "veredito": (f"claim_{int(tier)}x" if tier else
                         "sem_claim_30x" if ambos >= min_vitorias
                         else "inconclusivo_censura_ou_falha")}


def main():
    ficheiros = sorted(glob.glob("resultados/**/sprint30x.json",
                                 recursive=True))
    por_seed = {}
    variante = None
    for f in ficheiros:
        d = json.loads(Path(f).read_text())
        variante = d["variante"]
        por_seed[d["seed"]] = {r["condicao"]: r for r in d["resultados"]}
    pares, ref = [], []
    for seed in sorted(por_seed):
        r = por_seed[seed]
        if "BASE_FORTE" in r and "PILHA" in r \
                and "erro" not in r["BASE_FORTE"] \
                and "erro" not in r["PILHA"]:
            pares.append((r["BASE_FORTE"], r["PILHA"]))
        if "REF_BYTE" in r and "PILHA" in r \
                and "erro" not in r["REF_BYTE"] \
                and "erro" not in r["PILHA"]:
            d = s30.decomposicao(r["REF_BYTE"], r["PILHA"])
            ref.append({"seed": seed,
                        "ref_alcancou": r["REF_BYTE"].get("alcancou"),
                        "ganho_vs_ref_fraca": d["ganho_tempo"] if d else None})
    resultado = avaliar(pares, variante or "curta")
    resultado["variante"] = variante
    resultado["diagnostico_ref_byte_fraca_nao_e_claim"] = ref
    print(json.dumps(resultado, indent=1))


if __name__ == "__main__":
    main()
