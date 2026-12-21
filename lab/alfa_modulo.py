"""Screening Teoria Alfa-Modulo (preparado 2026-12-20, NAO lancado).

x = tamanho/frequencia do modulo. 8 condicoes shortlist (simulacao.py,
247 combos) + 3 controlos alfa fixo, celulas causais separadas:
  tamanho    C-estatica (candidata ChatGPT) x2, A-segura direta/inversa,
             A-loglin b<0 / b>0
  frequencia B-alfa (divida via alfa_m), B-sym (divida via multiplicador)
  controlos  alfa fixo -0.75 / -0.5 / 0.1
Protecoes em TODAS as condicoes (controlos incluidos, comparacao causal
limpa; desvio face ao historico sem piso, registado): probabilidade minima
p_min=2e-4 por modulo (mistura uniforme 2,86% com 143 modulos); divida
clipada a [-2,2]. Modelo 21,4M, 100 passos, batch 8, ctx 128, AdamW
lr 1e-3 constante sem scheduler/warmup, betas 0,9/0,95, wd 0,1 matrizes /
0 resto, clip 1,0. Mesma inicializacao e mesmo gerador por seed; ordem das
condicoes rodada por seed. Amostragem sequencial (1 uniforme + 1 offset por
sequencia em todas as condicoes): distribuicao identica a multinomial com
reposicao, consumo de RNG pareado; B-alfa recalcula p a cada sequencia
(upd=sequencia), as restantes a cada passo/lote.
Seeds proprias 112-119 (8, potencia; matriz 11x8 congelada 2026-12-20,
FREEZE.md A-H; nao reutilizar seeds de outras lanes).
PREFLIGHT OBRIGATORIO (FREEZE F): um job unico corre --preflight (sem
treinar), gera o manifesto real unico (143 modulos, hashes, JS real) como
artefacto; os jobs da matriz descarregam esse manifesto, abortam se o
hash/inventario/corpus/config locais diferirem dele e usam exatamente o
inventario/JS/config do manifesto. Treinar sem --manifesto aborta.
Depende de exp0003.py no mesmo diretorio (lab/ do repo de experimentos).
Nucleo de probabilidades em Python puro, testavel sem torch.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # testes do nucleo sem torch
    torch = None

PARAMS = 21_441_792
SEEDS = [112, 113, 114, 115, 116, 117, 118, 119]
M_ESPERADO = 143  # inventario real (preflight 2026-12-21: M=143;
# 144 era assumido da pre-auditoria, corrigido sem mudar condicoes/seeds)
P_MIN = 2e-4
DIVIDA_TETO = 2.0
ALFA_CLIP = 2.0  # limites L=-2, U=+2 (A-loglin e B-alfa)
TEMPERATURA = 1.0  # softmax(l_m / TEMPERATURA); sem temperatura livre
BETA_C = 0.0  # C-estatica: termo beta*d_m com beta exatamente 0
CFG = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=100)
MANIFESTO_VERSAO = "alfa-modulo-manifesto-preflight-v2"
MANIFESTO_PADRAO = "alfa-modulo-manifesto.json"

# Designacao registada (FREEZE G/H): nao confundir as tres distribuicoes.
DESIGNACAO = {
    "q_quota_base_pre_piso": "q_m=softmax(base*ln s_m), base=-0.75, "
        "PRE-piso: e o ALVO da divida B, fixa todo o run",
    "p_efetiva_pos_piso": "p_m=p_min+(1-M*p_min)*q_m: probabilidade "
        "EFETIVA de amostragem; NAO e o alvo da divida (quota nao "
        "inclui o piso, consequencia declarada em FREEZE E)",
    "c_observado": "c_m=n de sequencias ja selecionadas do modulo m, "
        "N=sum c_m: realizado observado; divida compara q_m*N (alvo) "
        "contra c_m (observado), nunca p_m*N",
    "divida_relativa": "divida RELATIVA A QUOTA-BASE PRE-PISO q: "
        "d_m=clip((q_m*N-c_m)/(1+N/M),-2,2)",
    "dependencia_unidade": "hipotese A (e B-alfa) dependente da "
        "unidade: l_m=alfa_m*ln(s_m) com s_m em BYTES; ln(bytes) "
        "carrega unidade -- trocar bytes->KB desloca l_m de "
        "-alfa_m*ln(1000), nao-constante quando alfa_m varia entre "
        "modulos/tempo, logo muda q; unidade bytes congelada",
    "b_alfa_logit": "B-alfa: alfa_m=clip(-0.75+4*d_m,-2,2), "
        "l_m=alfa_m*ln(s_m), s_m em bytes (idem dependencia)",
}

# Congelamento A-E (FREEZE.md). Strings canonicas registadas no artefacto.
FREEZE = {
    "versao": "alfa-modulo-freeze-2026-12-20-corr-m143",
    "A_tamanho": "s_m=len(modulos['treino'][m]) em bytes (1 byte=1 token), "
                 "modulo=1o componente do caminho Lib/, agregado, split "
                 "treino por hash, filtro s_m>200, fixo todo o run",
    "B_C_estatica": "r_m=s_m/mediana; z_m=(ln s_m-media(ln s))/sd_pop(ln s); "
                    "l_m=-lambda*(z_m-mu)^2+beta*d_m, beta=0; "
                    "q=softmax(l_m/T), T=1",
    "C_expoente": "l_m=alfa_m*ln(s_m); q=softmax(l_m/T), T=1; "
                  "A-segura-inversa alfa_m=-1+1/(1+0.3/r_m)=-0.3/(r_m+0.3); "
                  "A-loglin alfa_m=clip(a+b*ln(r_m),-2,2)",
    "D_piso": "p_m=p_min+(1-M*p_min)*q_m, p_min=2e-4, M=143, "
              "massa do piso=0.0286, identico nas 11 condicoes",
    "E_divida": "d_m=clip((q_m*N-c_m)/(1+N/M),-2,2), q=softmax(base*ln s) "
                "pre-piso; c=0,N=0 no inicio; d>0 subamostrado impulsiona; "
                "B-alfa k=4 upd=sequencia alfa_m=clip(-0.75+4*d_m,-2,2); "
                "B-sym beta=4 upd=passo l_m=-0.75*ln(s_m)+4*d_m",
    "F_preflight": "job preflight unico (--preflight, sem treinar) gera "
                   "manifesto real unico: 143 modulos nomes/tamanhos "
                   "bytes, mediana/media/sd, hash corpus/config/"
                   "manifesto SHA-256, JS real 8 dinamicas incl. JS "
                   "temporal par B-alfa/B-sym; matriz 11x8 seeds "
                   "112-119 inalterada, jobs needs preflight, "
                   "descarregam manifesto, abortam se hash/inventario/"
                   "corpus/config locais diferirem, usam exatamente "
                   "o manifesto; treinar sem manifesto aborta",
    "G_designacao_divida": DESIGNACAO["divida_relativa"] + "; "
                   + DESIGNACAO["q_quota_base_pre_piso"] + "; "
                   + DESIGNACAO["p_efetiva_pos_piso"] + "; "
                   + DESIGNACAO["c_observado"],
    "H_unidade": DESIGNACAO["dependencia_unidade"] + "; "
                 + DESIGNACAO["b_alfa_logit"],
    "seeds": SEEDS,
    "matriz": "11 condicoes x 8 seeds x 100 passos",
}

# alfa_equivalente: alfa fixo cuja distribuicao mais se aproxima (JS) na
# simulacao calibrada; controlo de exposicao media equivalente p/ finalistas
# (nao corre neste screening; entra na confirmacao de quem passar).
CONDICOES = [
    dict(nome="C-meio lambda=1 mu=0", familia="C-estatica", celula="tamanho",
         lam=1.0, mu=0.0, alfa_equivalente=0.0, js_alfa_equivalente=0.05713),
    dict(nome="C-deslocado lambda=2 mu=-1", familia="C-estatica", celula="tamanho",
         lam=2.0, mu=-1.0, alfa_equivalente=-0.52, js_alfa_equivalente=0.10267),
    dict(nome="A-segura-direta escala=3xmed", familia="A-segura-direta",
         celula="tamanho", escala_mult_mediana=3.0,
         alfa_equivalente=-0.75, js_alfa_equivalente=0.0293),
    dict(nome="A-segura-inversa escala=0.3xmed", familia="A-segura-inversa",
         celula="tamanho", escala_mult_mediana=0.3,
         alfa_equivalente=0.68, js_alfa_equivalente=0.02034),
    dict(nome="A-loglin a=2 b=-0.5", familia="A-loglin", celula="tamanho",
         a=2.0, b=-0.5, alfa_equivalente=-0.08, js_alfa_equivalente=0.17838),
    dict(nome="A-loglin a=-0.5 b=0.1", familia="A-loglin", celula="tamanho",
         a=-0.5, b=0.1, alfa_equivalente=0.85, js_alfa_equivalente=0.01189),
    dict(nome="B-alfa base=-0.75 k=4 upd=sequencia", familia="B-alfa",
         celula="frequencia", base=-0.75, coef=4.0, atualizacao="sequencia",
         alfa_equivalente=-0.75, js_alfa_equivalente=0.00007),
    dict(nome="B-sym base=-0.75 beta=4 upd=passo", familia="B-sym",
         celula="frequencia", base=-0.75, coef=4.0, atualizacao="passo",
         alfa_equivalente=-0.75, js_alfa_equivalente=0.00007),
    dict(nome="CONTROLO fixo -0.75", familia="controlo", celula="controlo",
         alfa=-0.75, alfa_equivalente=-0.75, js_alfa_equivalente=0.0),
    dict(nome="CONTROLO fixo -0.5", familia="controlo", celula="controlo",
         alfa=-0.5, alfa_equivalente=-0.5, js_alfa_equivalente=0.0),
    dict(nome="CONTROLO fixo 0.1", familia="controlo", celula="controlo",
         alfa=0.1, alfa_equivalente=0.1, js_alfa_equivalente=0.0),
]


def alfa_segura(x):
    """Versao segura do hugi: alfa=-1+1/(1+x), x>=0 adimensional normalizado.
    x=0 -> 0; x=1 -> -0,5; x->inf -> -1. Limitada, nao calibrada."""
    return -1.0 + 1.0 / (1.0 + x)


def inventario_modulos(modulos):
    """Inventario congelado A: modulos = dict nome->sequencia (treino) ou
    dict nome->int (teste sintetico). s_m = len(...) em bytes; ordem =
    nomes ordenados; mediana = statistics.median (M=143 impar: valor
    central dos tamanhos ordenados); sd de ln(s) POPULACIONAL (÷M)."""
    nomes = sorted(modulos)
    tamanhos = [int(modulos[n]) if isinstance(modulos[n], (int, float))
                else len(modulos[n]) for n in nomes]
    logs = [math.log(v) for v in tamanhos]
    canonico = json.dumps([[n, t] for n, t in zip(nomes, tamanhos)],
                          separators=(",", ":"), ensure_ascii=False)
    return {
        "nomes": nomes, "tamanhos_bytes": tamanhos, "M": len(nomes),
        "total_bytes_modulos": sum(tamanhos),
        "min_bytes": min(tamanhos), "max_bytes": max(tamanhos),
        "mediana_bytes": statistics.median(tamanhos),
        "media_bytes": statistics.fmean(tamanhos),
        "sd_populacional_bytes": statistics.pstdev(tamanhos),
        "media_ln_tamanho": statistics.fmean(logs),
        "sd_populacional_ln_tamanho": statistics.pstdev(logs),
        "hash_inventario_sha256": hashlib.sha256(
            canonico.encode("utf-8")).hexdigest(),
        "definicao": FREEZE["A_tamanho"],
    }


def divida(q, contagens, n_total, m):
    """Divida de cobertura E, exata: d_m = clip((q_m*N - c_m)/(1+N/M),-2,2).
    q = distribuicao base PRE-piso softmax(base*ln s_m), fixa; c_m = vezes
    que m foi selecionado ate agora; N = total selecionado. Inicio c=0,N=0
    => d=0. Sinal: d>0 subamostrado face a quota (impulsiona), d<0
    sobreamostrado (suprime). Nao selecionados: c inalterado, d sobe via
    termo q_m*N na proxima recomputacao."""
    return [max(-DIVIDA_TETO, min(DIVIDA_TETO,
            (q[i] * n_total - contagens[i]) / (1.0 + n_total / m)))
            for i in range(m)]


def _softmax(logw):
    mx = max(logw)
    w = [math.exp(v - mx) for v in logw]
    tot = sum(w)
    return [v / tot for v in w]


def alfa_m_lista(cond, tamanhos, contagens=None, n_total=0):
    """alfa_m por modulo onde a familia o define; None em C-estatica
    (logit direto, sem expoente). r_m = s_m/mediana."""
    m = len(tamanhos)
    mediana = statistics.median(tamanhos)
    fam = cond["familia"]
    if fam == "controlo":
        return [cond["alfa"]] * m
    if fam == "C-estatica":
        return None
    if fam == "A-segura-direta":  # x=r/3; alfa=-1+1/(1+r/3)=-r/(r+3)
        return [alfa_segura((s / mediana) / cond["escala_mult_mediana"])
                for s in tamanhos]
    if fam == "A-segura-inversa":  # x=0.3/r; alfa=-0.3/(r+0.3)
        return [alfa_segura(cond["escala_mult_mediana"] / (s / mediana))
                for s in tamanhos]
    if fam == "A-loglin":  # clip(a+b*ln r_m, L=-2, U=+2)
        return [max(-ALFA_CLIP, min(ALFA_CLIP,
                cond["a"] + cond["b"] * math.log(s / mediana)))
                for s in tamanhos]
    if fam == "B-alfa":  # clip(base+k*d_m,-2,2), k=4 congelado
        logs = [math.log(s) for s in tamanhos]
        q = _softmax([cond["base"] * v for v in logs])
        d = divida(q, contagens or [0] * m, n_total, m)
        return [max(-ALFA_CLIP, min(ALFA_CLIP,
                cond["base"] + cond["coef"] * d[i])) for i in range(m)]
    if fam == "B-sym":  # logit direto, sem alfa_m
        return None
    raise ValueError(f"familia desconhecida: {fam}")


def logits(cond, tamanhos, contagens=None, n_total=0):
    """l_m exatos B/C/E. Expoente vira probabilidade por l_m=alfa_m*ln(s_m)
    (ln do tamanho absoluto, NAO ln r_m: com alfa_m variavel a diferenca
    alfa_m*ln(mediana) nao e constante) e q=softmax(l_m/T), T=1."""
    m = len(tamanhos)
    logs = [math.log(s) for s in tamanhos]
    fam = cond["familia"]
    if fam == "C-estatica":
        media = statistics.fmean(logs)
        sd = statistics.pstdev(logs)  # populacional, denominador M
        z = [(v - media) / sd for v in logs]
        # beta*d_m com beta=BETA_C=0 exatamente: sem entrada de divida
        return [-cond["lam"] * (z[i] - cond["mu"]) ** 2 + BETA_C * 0.0
                for i in range(m)]
    if fam == "B-sym":  # l_m = base*ln(s_m) + beta*d_m, beta=4 congelado
        q = _softmax([cond["base"] * v for v in logs])
        d = divida(q, contagens or [0] * m, n_total, m)
        return [cond["base"] * logs[i] + cond["coef"] * d[i]
                for i in range(m)]
    alfa = alfa_m_lista(cond, tamanhos, contagens, n_total)
    return [alfa[i] * logs[i] for i in range(m)]


def probabilidades(cond, tamanhos, contagens=None, n_total=0):
    """p_m = p_min + (1-M*p_min)*q_m, q=softmax(l_m/T), T=1 (D).
    M=143, p_min=2e-4 => massa do piso 0,0286; mesmo mecanismo nas 11
    condicoes, 3 controlos fixos incluidos."""
    m = len(tamanhos)
    q = _softmax([v / TEMPERATURA
                  for v in logits(cond, tamanhos, contagens, n_total)])
    return [P_MIN + (1 - m * P_MIN) * v for v in q]


def js_divergencia(p, q):
    """Jensen-Shannon em nats (max ln2), como na simulacao."""
    def kl(a, b):
        return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)
    m = [(x + y) / 2 for x, y in zip(p, q)]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def trajetoria_media_b_mc(cond, tamanhos, passos=100, batch=8,
                          reps=1000, seed=20261220):
    """p medio (sobre reps e sub-atualizacoes) POR PASSO de uma condicao
    B, Monte Carlo vetorizado (numpy, RNG proprio seed fixa: nao toca no
    RNG de treino). Replica a ordem E: d/p calculados ANTES da selecao a
    partir de c,N passados; c,N so atualizam depois de selecionar;
    B-alfa recomputa por sequencia, B-sym uma vez por passo (p fixo nas
    8 sequencias do lote). Devolve lista passos x M."""
    import numpy as np
    s = np.asarray(tamanhos, dtype=float)
    m = len(s)
    log_s = np.log(s)
    q = np.exp(cond["base"] * log_s - (cond["base"] * log_s).max())
    q = q / q.sum()
    rng = np.random.default_rng(seed)
    c = np.zeros((reps, m))
    trajetoria = []
    sub = batch if cond.get("atualizacao") == "sequencia" else 1
    for _ in range(passos):
        p_passo = np.zeros(m)
        for _ in range(sub):
            n = c.sum(axis=1, keepdims=True)
            d = np.clip((q[None, :] * n - c) / (1.0 + n / m),
                        -DIVIDA_TETO, DIVIDA_TETO)
            if cond["familia"] == "B-alfa":
                alfa = np.clip(cond["base"] + cond["coef"] * d,
                               -ALFA_CLIP, ALFA_CLIP)
                logw = alfa * log_s[None, :]
            else:  # B-sym
                logw = cond["base"] * log_s[None, :] + cond["coef"] * d
            logw = logw - logw.max(axis=1, keepdims=True)
            w = np.exp(logw)
            p = P_MIN + (1 - m * P_MIN) * (w / w.sum(axis=1, keepdims=True))
            p_passo += p.mean(axis=0) / sub
            draws = batch // sub
            u = rng.random((reps, draws, 1))
            esc = (u > np.cumsum(p, axis=1)[:, None, :]).sum(axis=2)
            idx = (np.arange(reps)[:, None] * m + esc).ravel()
            np.add.at(c.ravel(), idx, 1)
        trajetoria.append((p_passo / p_passo.sum()).tolist())
    return trajetoria


def distribuicao_media_b_mc(cond, tamanhos, passos=100, batch=8,
                            reps=1000, seed=20261220):
    """p medio no tempo (media dos p por passo) de uma condicao B."""
    traj = trajetoria_media_b_mc(cond, tamanhos, passos, batch, reps, seed)
    m = len(tamanhos)
    p_media = [sum(traj[t][i] for t in range(len(traj))) / len(traj)
               for i in range(m)]
    tot = sum(p_media)
    return [v / tot for v in p_media]


# Janelas temporais congeladas p/ JS do par B (passos 1-indexados)
JANELAS_JS_TEMPORAL = [(1, 10), (11, 25), (26, 50), (51, 100)]


def relatorio_js_temporal_b(tamanhos, trajetorias, p_controlo_base):
    """Diferencas TEMPORAIS do par B-alfa/B-sym: JS entre as duas por
    janela de passos (p medio da janela), JS de cada uma ao controlo
    base -0.75 por janela e JS janela-final vs janela-inicial de cada
    uma. No inicio (d=0) ambas sao identicas ao controlo: JS=0."""
    nomes = list(trajetorias)  # [B-alfa, B-sym] ordem CONDICOES
    medias = {}
    for nome, traj in trajetorias.items():
        medias[nome] = {}
        for ini, fim in JANELAS_JS_TEMPORAL:
            janela = traj[ini - 1:fim]
            p = [sum(passo[i] for passo in janela) / len(janela)
                 for i in range(len(tamanhos))]
            tot = sum(p)
            medias[nome][f"passos_{ini}_{fim}"] = [v / tot for v in p]
    janelas = [f"passos_{i}_{f}" for i, f in JANELAS_JS_TEMPORAL]
    a, b = nomes[0], nomes[1]
    return {
        "par": [a, b], "janelas": janelas,
        "js_par_b_alfa_b_sym_por_janela": {
            j: round(js_divergencia(medias[a][j], medias[b][j]), 6)
            for j in janelas},
        "js_ao_controlo_base_por_janela": {
            nome: {j: round(js_divergencia(medias[nome][j],
                                           p_controlo_base), 6)
                   for j in janelas} for nome in nomes},
        "js_janela_final_vs_inicial": {
            nome: round(js_divergencia(medias[nome][janelas[-1]],
                                       medias[nome][janelas[0]]), 6)
            for nome in nomes},
        "nota": "p medio MC por janela; inicio d=0 identico ao controlo "
                "base (JS inicial 0); divergencia temporal e o sinal "
                "que separa os mecanismos B",
    }


def relatorio_js(tamanhos, reps=1000, seed=20261220):
    """JS par-a-par entre as 8 dinamicas da shortlist + JS aos 3 controlos.
    Estaticas: p exato. B: p medio no tempo (MC 100 passos) e tambem p
    inicial (d=0, identico ao controlo base por construcao)."""
    dinamicas = [c for c in CONDICOES if c["familia"] != "controlo"]
    controlos = [c for c in CONDICOES if c["familia"] == "controlo"]
    dists, metodo, trajetorias_b = {}, {}, {}
    for c in dinamicas:
        if c["familia"] in ("B-alfa", "B-sym"):
            traj = trajetoria_media_b_mc(c, tamanhos, reps=reps, seed=seed)
            trajetorias_b[c["nome"]] = traj
            p_media = [sum(passo[i] for passo in traj) / len(traj)
                       for i in range(len(tamanhos))]
            tot = sum(p_media)
            dists[c["nome"]] = [v / tot for v in p_media]
            metodo[c["nome"]] = f"p medio MC {reps} reps x100 passos"
        else:
            dists[c["nome"]] = probabilidades(c, tamanhos)
            metodo[c["nome"]] = "p exato"
    p_ctrl = {c["nome"]: probabilidades(c, tamanhos) for c in controlos}
    nomes = [c["nome"] for c in dinamicas]
    return {
        "unidade": "nats", "metodo": metodo, "mc_seed": seed, "mc_reps": reps,
        "js_temporal_b": relatorio_js_temporal_b(
            tamanhos, trajetorias_b, p_ctrl["CONTROLO fixo -0.75"]),
        "js_entre_8_dinamicas": {
            a: {b: round(js_divergencia(dists[a], dists[b]), 6) for b in nomes}
            for a in nomes},
        "js_aos_controlos": {
            a: {k: round(js_divergencia(dists[a], v), 6)
                for k, v in p_ctrl.items()} for a in nomes},
        "js_b_inicial_ao_controlo_base": {
            c["nome"]: round(js_divergencia(
                probabilidades(c, tamanhos, [0] * len(tamanhos), 0),
                p_ctrl["CONTROLO fixo -0.75"]), 12)
            for c in dinamicas if c["familia"] in ("B-alfa", "B-sym")},
    }


def hash_canonico(obj):
    """SHA-256 do JSON canonico (chaves ordenadas, sem espacos)."""
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")).hexdigest()


def gerar_manifesto(inventario, corpus, js_real=None, cfg=None):
    """Manifesto UNICO do preflight (FREEZE F), selado por hash.
    inventario = inventario_modulos(modulos['treino']) real (143);
    corpus = info de exp0003.carregar_corpus() (hash_global);
    js_real = relatorio_js(tamanhos) (calculado aqui se nao vier)."""
    cfg = dict(CFG if cfg is None else cfg)
    if inventario["M"] != M_ESPERADO:
        raise ValueError(f"preflight: M={inventario['M']} != {M_ESPERADO}")
    if inventario["min_bytes"] <= 200:
        raise ValueError(f"preflight: min_bytes={inventario['min_bytes']}")
    if not corpus.get("hash_global"):
        raise ValueError("preflight: corpus sem hash_global")
    if js_real is None:
        js_real = relatorio_js(inventario["tamanhos_bytes"])
    manifesto = {
        "tipo": MANIFESTO_VERSAO,
        "gerado_por": "job preflight unico (--preflight, sem treinar); "
                      "jobs da matriz consomem exatamente este artefacto",
        "matriz": FREEZE["matriz"], "seeds": SEEDS,
        "condicoes_parametros": CONDICOES,
        "config": cfg, "config_hash_sha256": hash_canonico(cfg),
        "p_min": P_MIN, "divida_teto": DIVIDA_TETO,
        "temperatura": TEMPERATURA, "beta_c": BETA_C,
        "corpus": corpus, "corpus_hash_sha256": corpus["hash_global"],
        "inventario_modulos": inventario,
        "inventario_hash_sha256": inventario["hash_inventario_sha256"],
        "freeze": FREEZE, "freeze_hash_sha256": hash_canonico(FREEZE),
        "designacao": DESIGNACAO,
        "js_real_pre_treino": js_real,
    }
    manifesto["hash_manifesto_sha256"] = hash_canonico(manifesto)
    return manifesto


def verificar_manifesto(manifesto, inventario_local, corpus_local,
                        cfg=None):
    """Aborta (ValueError) se QUALQUER coisa diferir do manifesto:
    selo hash, tipo/matriz/seeds/condicoes, config, corpus, inventario
    local (nomes+tamanhos exatos) ou JS em falta. Devolve True se ok;
    quem treina usa inventario/JS/config DO MANIFESTO, nao os locais."""
    cfg = dict(CFG if cfg is None else cfg)
    selo = manifesto.get("hash_manifesto_sha256")
    sem_selo = {k: v for k, v in manifesto.items()
                if k != "hash_manifesto_sha256"}
    if selo != hash_canonico(sem_selo):
        raise ValueError("ABORTA: hash_manifesto_sha256 nao confere "
                         "(manifesto adulterado ou truncado)")
    if manifesto.get("tipo") != MANIFESTO_VERSAO:
        raise ValueError(f"ABORTA: tipo de manifesto "
                         f"{manifesto.get('tipo')!r} != {MANIFESTO_VERSAO}")
    if manifesto.get("seeds") != SEEDS or \
            manifesto.get("condicoes_parametros") != CONDICOES or \
            manifesto.get("matriz") != FREEZE["matriz"]:
        raise ValueError("ABORTA: matriz/seeds/condicoes do manifesto "
                         "diferem do congelado 11x8 seeds 112-119")
    if manifesto.get("config") != cfg or \
            manifesto.get("config_hash_sha256") != hash_canonico(cfg):
        raise ValueError("ABORTA: config do manifesto difere da "
                         "congelada (hash config)")
    if manifesto.get("freeze_hash_sha256") != hash_canonico(FREEZE):
        raise ValueError("ABORTA: freeze do manifesto difere do codigo")
    if corpus_local.get("hash_global") != \
            manifesto.get("corpus_hash_sha256"):
        raise ValueError("ABORTA: hash do corpus local "
                         f"{corpus_local.get('hash_global')} != manifesto "
                         f"{manifesto.get('corpus_hash_sha256')}")
    inv_m = manifesto.get("inventario_modulos") or {}
    if inventario_local["hash_inventario_sha256"] != \
            inv_m.get("hash_inventario_sha256") or \
            inventario_local["nomes"] != inv_m.get("nomes") or \
            inventario_local["tamanhos_bytes"] != \
            inv_m.get("tamanhos_bytes"):
        raise ValueError("ABORTA: inventario local (nomes/tamanhos/"
                         "hash) difere do manifesto do preflight")
    if inv_m.get("M") != M_ESPERADO or inv_m.get("min_bytes", 0) <= 200:
        raise ValueError("ABORTA: inventario do manifesto sem "
                         f"M={M_ESPERADO}/min>200")
    js = manifesto.get("js_real_pre_treino") or {}
    if len(js.get("js_entre_8_dinamicas") or {}) != 8 or \
            "js_par_b_alfa_b_sym_por_janela" not in \
            (js.get("js_temporal_b") or {}):
        raise ValueError("ABORTA: manifesto sem JS real das 8 "
                         "dinamicas / JS temporal do par B")
    return True


def nomes_tamanhos_do_manifesto(manifesto, modulos):
    """Nomes/tamanhos EXATAMENTE como no manifesto, apos conferir que o
    dicionario local de modulos tem os mesmos nomes e tamanhos."""
    inv = manifesto["inventario_modulos"]
    nomes, tamanhos = inv["nomes"], inv["tamanhos_bytes"]
    if sorted(modulos) != nomes or \
            [len(modulos[n]) for n in nomes] != tamanhos:
        raise ValueError("ABORTA: modulos locais diferem do manifesto")
    return nomes, tamanhos


def metricas_distribuicao(p, contagens):
    ent = -sum(v * math.log(v) for v in p)
    total = sum(contagens.values()) or 1
    realizadas = sorted(contagens.values(), reverse=True)
    shares = [c / total for c in contagens.values()]
    ent_real = -sum(v * math.log(v) for v in shares)
    return {
        "entropia_nats": round(ent, 4),
        "modulos_efetivos": round(math.exp(ent), 2),
        "top10_esperado": round(sum(sorted(p, reverse=True)[:10]), 4),
        "p_min_observado": min(p),
        "top10_realizado": round(sum(realizadas[:10]) / total, 4),
        "efetivos_realizados": round(math.exp(ent_real), 2),
        "modulos_distintos_amostrados": len(contagens),
        "sequencias_amostradas": total,
    }


def lote(cond, modulos, nomes, tamanhos, batch, ctx, ger, contagens, estado):
    """Amostra batch sequencias. estado={'n': total ja amostrado}.
    Recalcula p por sequencia se atualizacao=sequencia, senao por passo."""
    xs, ys = [], []
    p = None
    for _ in range(batch):
        if p is None or cond.get("atualizacao") == "sequencia":
            lista = [contagens.get(n, 0) for n in nomes]
            p = probabilidades(cond, tamanhos, lista, estado["n"])
        u = float(torch.rand((), generator=ger))
        acum, esc = 0.0, len(nomes) - 1
        for i, v in enumerate(p):
            acum += v
            if u < acum:
                esc = i
                break
        contagens[nomes[esc]] += 1
        estado["n"] += 1
        d = modulos[nomes[esc]]
        j = int(torch.randint(len(d) - ctx - 1, (1,), generator=ger))
        xs.append(d[j:j + ctx])
        ys.append(d[j + 1:j + ctx + 1])
    return torch.stack(xs), torch.stack(ys), p


def treinar(cond, seed, cfg, val, modulos, estado_inicial, manifesto=None):
    import exp0003 as base
    if manifesto is not None:  # usa EXATAMENTE o inventario do preflight
        nomes, tamanhos = nomes_tamanhos_do_manifesto(manifesto, modulos)
    else:
        nomes = sorted(modulos)
        tamanhos = [len(modulos[n]) for n in nomes]
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado_inicial))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    estado = {"n": 0}
    p_inicial = probabilidades(cond, tamanhos)
    alfa_ini = alfa_m_lista(cond, tamanhos)
    t0 = time.perf_counter()
    p_final = p_inicial
    for _ in range(cfg["passos"]):
        x, y, p_final = lote(cond, modulos, nomes, tamanhos, cfg["batch"],
                             cfg["ctx"], ger, contagens, estado)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    lista_final = [contagens.get(n, 0) for n in nomes]
    alfa_fim = alfa_m_lista(cond, tamanhos, lista_final, estado["n"])
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    return {
        "condicao": cond["nome"], "familia": cond["familia"],
        "celula_causal": cond["celula"], "seed": seed,
        "loss_validacao_final": round(v, 4), "tempo_s": round(dt, 2),
        "alfa_equivalente": cond["alfa_equivalente"],
        "js_alfa_equivalente": cond["js_alfa_equivalente"],
        "distribuicao_inicial": metricas_distribuicao(p_inicial, contagens),
        "distribuicao_final": metricas_distribuicao(p_final, contagens),
        "alfa_m_inicial_min_max": ([min(alfa_ini), max(alfa_ini)]
                                   if alfa_ini else None),
        "alfa_m_final_min_max": ([min(alfa_fim), max(alfa_fim)]
                                 if alfa_fim else None),
        "contagens_por_modulo": dict(sorted(contagens.items())),
    }


def preflight(caminho_saida):
    """Job unico: carrega corpus real, gera manifesto selado, NAO treina
    (nenhum modelo e criado). Devolve o manifesto."""
    import exp0003 as base
    _, _val, corpus, modulos = base.carregar_corpus()
    inventario = inventario_modulos(modulos["treino"])
    manifesto = gerar_manifesto(inventario, corpus)
    Path(caminho_saida).write_text(json.dumps(manifesto, indent=2))
    js_b = manifesto["js_real_pre_treino"]["js_temporal_b"]
    print(f"PREFLIGHT OK M={inventario['M']} "
          f"mediana={inventario['mediana_bytes']} "
          f"media={inventario['media_bytes']:.1f} "
          f"sd_pop_bytes={inventario['sd_populacional_bytes']:.1f} "
          f"sd_pop_ln={inventario['sd_populacional_ln_tamanho']:.4f}",
          flush=True)
    print(f"PREFLIGHT corpus_hash={manifesto['corpus_hash_sha256']} "
          f"config_hash={manifesto['config_hash_sha256']} "
          f"inventario_hash={manifesto['inventario_hash_sha256']} "
          f"manifesto_hash={manifesto['hash_manifesto_sha256']}",
          flush=True)
    print(f"PREFLIGHT JS temporal par B-alfa/B-sym por janela: "
          f"{js_b['js_par_b_alfa_b_sym_por_janela']}", flush=True)
    print(f"PREFLIGHT manifesto escrito em {caminho_saida} "
          f"(sem treinar)", flush=True)
    return manifesto


def main(argv=None):
    ap = argparse.ArgumentParser(description="Alfa-Modulo screening")
    ap.add_argument("--preflight", action="store_true",
                    help="gera manifesto unico e sai, sem treinar")
    ap.add_argument("--manifesto-out", default=MANIFESTO_PADRAO,
                    help="destino do manifesto no modo --preflight")
    ap.add_argument("--manifesto",
                    default=os.environ.get("ALFA_MODULO_MANIFESTO"),
                    help="manifesto do preflight (obrigatorio p/ treinar)")
    args = ap.parse_args(argv)
    if args.preflight:
        preflight(args.manifesto_out)
        return
    if not args.manifesto or not Path(args.manifesto).is_file():
        ap.error("ABORTA: treinar exige --manifesto do job preflight "
                 "(preflight obrigatorio, FREEZE F)")
    manifesto = json.loads(Path(args.manifesto).read_text())
    import exp0003 as base
    cfg = dict(CFG)
    _, val, corpus, modulos = base.carregar_corpus()
    inventario_local = inventario_modulos(modulos["treino"])
    try:
        verificar_manifesto(manifesto, inventario_local, corpus, cfg)
    except ValueError as e:
        sys.exit(str(e))
    # Daqui em diante: inventario/JS/config EXATAMENTE os do manifesto.
    inventario = manifesto["inventario_modulos"]
    js_real = manifesto["js_real_pre_treino"]
    cfg = dict(manifesto["config"])
    seed = int(os.environ.get("SEED", "112"))
    assert seed in SEEDS, f"seed fora da matriz congelada 112-119: {seed}"
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    rot = seed % len(CONDICOES)
    ordem = CONDICOES[rot:] + CONDICOES[:rot]
    res = [treinar(c, seed, cfg, val, modulos["treino"], estado,
                   manifesto=manifesto) for c in ordem]
    res.sort(key=lambda r: r["condicao"])
    Path("alfa-modulo.json").write_text(json.dumps({
        "experimento": "ALFA-MODULO-SCREENING", "cientifico": False,
        "seed": seed, "ordem_execucao": [c["nome"] for c in ordem],
        "config": cfg, "p_min": P_MIN, "divida_teto": DIVIDA_TETO,
        "freeze": FREEZE,
        "freeze_hash_sha256": manifesto["freeze_hash_sha256"],
        "manifesto_preflight": {
            "tipo": manifesto["tipo"],
            "hash_manifesto_sha256": manifesto["hash_manifesto_sha256"],
            "corpus_hash_sha256": manifesto["corpus_hash_sha256"],
            "config_hash_sha256": manifesto["config_hash_sha256"],
            "inventario_hash_sha256":
                manifesto["inventario_hash_sha256"],
            "verificado_contra_local": True,
            "fonte_inventario_js_config": "manifesto do preflight",
        },
        "designacao": DESIGNACAO,
        "condicoes_parametros": CONDICOES,
        "inventario_modulos": inventario, "js_real_pre_treino": js_real,
        "corpus": corpus, "resultados": res}, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              f"loss={r['loss_validacao_final']} tempo={r['tempo_s']} "
              f"distintos={r['distribuicao_final']['modulos_distintos_amostrados']}",
              flush=True)


if __name__ == "__main__":
    main()
