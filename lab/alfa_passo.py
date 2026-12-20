"""Screening da Teoria Alfa-Passo, matriz final reconciliada (NAO executado).

Teoria do hugi (2026-12-20): alfa como funcao do passo do treino.
Revisao do ChatGPT (2026-12-20, modo Pensar): Fase 0 (simulacao)
aprovada; Fase 1 aprovada condicionalmente com as especificacoes
congeladas em FREEZE.md (matriz 11x8, seeds 88-95, inalterada).
Convencao congelada: u=(s-1)/(T-1), s=passo 1..T, g(0)=0, g(1)=1,
alfa(u)=alfa_inicio+(alfa_fim-alfa_inicio)*g(u). (Equivale a f=1-g da
simulacao da Fase 0; trajetorias numericamente identicas.)
Literal do hugi alfa=-5+0.1/s fica so na simulacao (equivale a fixo -5:
JS instantanea media ~7e-7, modulos efetivos ~1,3).

Matriz final: 8 trajetorias dinamicas (4 pares reversos, mesmos
extremos nucleo 0.1/-0.75: racional kappa=0.25, linear, degrau 50%,
exponencial kappa=0.1) + 3 controlos fixos (-0.75/-0.5/0.1)
= 11 condicoes x seeds novas 88-95 x 100 passos = 88 treinos.
Controlos de alfa medio e de alfa_eff (exposicao equivalente via JS)
NAO entram no screening: sao da fase de finalistas, calculados por
condicao a partir dos tamanhos reais (registados aqui no resultado).

Config: modelo 21,4M, batch 8, ctx 128, FP32 (sem autocast), AdamW
lr 1e-3 constante (sem scheduler/warmup), betas 0.9/0.95, weight decay
0.1 em matrizes e 0 no resto, clip 1.0. Mesma inicializacao por seed.
RNGs separados: inicializacao seed, uniformes de modulo seed+100000,
uniformes de posicao seed+200000, ordem seed+300000. Common random
numbers: os mesmos uniformes (passo x batch) sao reutilizados em todas
as condicoes da seed; o modulo sai por CDF inversa de p_alfa(t) e a
posicao pela mesma fracao dentro do modulo escolhido. Ordem baralhada
equilibrada: pares de seeds (88,89),(90,91),(92,93),(94,95); a seed par
baralha com a stream de ordem seed+300000 e a impar usa a ordem inversa,
logo a posicao media de cada condicao nas 8 seeds e exatamente 5.0
(centro de 0..10), cancelando deriva linear de tempo/maquina.

Metrica primaria: loss de validacao final no conjunto fixo de validacao
(split por hash de modulo do corpus congelado; janelas fixas do
avaliador), nunca lido por qualquer controlador - alfa(t) e funcao
predeterminada do passo, sem feedback de loss. Secundarias: tempo_s,
throughput_tokens_s e loss de treino (media e ultimo passo).
Delta_min pre-registado: 0.01 de loss. Desempate pre-registado em
selecionar_finalistas(): se >2 dinamicas passarem, ordena por diferenca
emparelhada media vs melhor fixo (mais negativa primeiro) e ficam 2. Imports de torch/exp0003 sao
preguicosos para as funcoes puras serem testaveis sem torch
(test_alfa_passo.py). No repo espera exp0003.py em lab/.
"""
import bisect, copy, json, math, os, random, time
from collections import Counter
from pathlib import Path

PARAMS = 21_441_792
PASSOS = 100
SEEDS = list(range(88, 96))  # 88-95, novas, emparelhadas
DELTA_MIN = 0.01

DINAMICAS = [
    {"nome": "AP1-racional-descida", "familia": "racional",
     "parametro": 0.25, "a0": 0.1, "af": -0.75},
    {"nome": "AP2-racional-subida", "familia": "racional",
     "parametro": 0.25, "a0": -0.75, "af": 0.1},
    {"nome": "AP3-linear-descida", "familia": "linear",
     "parametro": None, "a0": 0.1, "af": -0.75},
    {"nome": "AP4-linear-subida", "familia": "linear",
     "parametro": None, "a0": -0.75, "af": 0.1},
    {"nome": "AP5-degrau-descida", "familia": "degrau",
     "parametro": 0.5, "a0": 0.1, "af": -0.75},
    {"nome": "AP6-degrau-subida", "familia": "degrau",
     "parametro": 0.5, "a0": -0.75, "af": 0.1},
    {"nome": "AP7-exponencial-rapida-descida", "familia": "exponencial",
     "parametro": 0.1, "a0": 0.1, "af": -0.75},
    {"nome": "AP8-exponencial-rapida-subida", "familia": "exponencial",
     "parametro": 0.1, "a0": -0.75, "af": 0.1},
]
FIXOS = [-0.75, -0.5, 0.1]


# ---------------------------------------------------------------- puras
def alfa_literal(s):
    """Conta original do hugi, s=passo desde 1: alfa=-5+0.1/s.
    So simulacao; nunca entra em treino."""
    return -5.0 + 0.1 / s


def g(familia, parametro, u):
    """g(u) congelada: g(0)=0, g(1)=1. Formulas exatas por familia:
    racional k:  g(u) = u(1+k)/(k+u)          [AP1/AP2, k=0.25]
    linear:      g(u) = u                     [AP3/AP4]
    degrau c:    g(u) = 0 se u<c, senao 1     [AP5/AP6, c=0.5]
    exponencial: g(u) = (1-exp(-u/k))/(1-exp(-1/k))  [AP7/AP8, k=0.1]
    cosseno:     g(u) = (1-cos(pi u))/2       [so Fase 0, fora da matriz]
    """
    if familia == "racional":
        k = parametro
        return u * (1 + k) / (k + u)
    if familia == "exponencial":
        k = parametro
        return (1 - math.exp(-u / k)) / (1 - math.exp(-1 / k))
    if familia == "linear":
        return u
    if familia == "cosseno":
        return (1 - math.cos(math.pi * u)) / 2
    if familia == "degrau":
        return 0.0 if u < parametro else 1.0
    raise ValueError(f"familia desconhecida: {familia}")


def alfa_no_passo(cond, t, T=PASSOS):
    """Alfa no passo t (0-indexado; s=t+1, u=t/(T-1)). Funcao pura."""
    if cond["familia"] == "fixo":
        return cond["a0"]
    u = t / (T - 1)
    return cond["a0"] + (cond["af"] - cond["a0"]) * g(
        cond["familia"], cond["parametro"], u)


def trajetoria(cond, T=PASSOS):
    return [alfa_no_passo(cond, t, T) for t in range(T)]


def alfa_medio(cond, T=PASSOS):
    traj = trajetoria(cond, T)
    return sum(traj) / len(traj)


def montar_condicoes():
    condicoes = [dict(c, tipo="dinamica") for c in DINAMICAS]
    for v in FIXOS:
        condicoes.append({"nome": f"FIXO{v:+.2f}", "familia": "fixo",
                          "parametro": None, "a0": v, "af": v, "tipo": "fixo"})
    return condicoes


def ordem_da_seed(seed, condicoes):
    """Ordem baralhada equilibrada, stream RNG propria (seed+300000).

    Pares (88,89),(90,91),(92,93),(94,95): a seed par do par baralha com
    Random(seed_par+300000); a seed impar usa exatamente a ordem inversa.
    Posicao media de cada condicao nas 8 seeds = 5.0 exato (centro de
    0..10): deriva linear de tempo/maquina cancela entre condicoes.
    Nao muta a lista de entrada.
    """
    seed_par = seed if seed % 2 == 0 else seed - 1
    ordem = list(condicoes)
    random.Random(seed_par + 300000).shuffle(ordem)
    if seed % 2 == 1:
        ordem.reverse()
    return ordem


def uniformes_da_seed(seed, T, batch):
    """Common random numbers: mesmos uniformes em todas as condicoes.
    Streams separadas para modulo e posicao."""
    g_mod = random.Random(seed + 100000)
    g_pos = random.Random(seed + 200000)
    u_mod = [[g_mod.random() for _ in range(batch)] for _ in range(T)]
    u_pos = [[g_pos.random() for _ in range(batch)] for _ in range(T)]
    return u_mod, u_pos


def escolher_por_uniforme(probabilidades, u):
    """CDF inversa: indice do modulo para o uniforme u em [0,1)."""
    acum, cdf = 0.0, []
    for p in probabilidades:
        acum += p
        cdf.append(acum)
    return min(bisect.bisect_left(cdf, u), len(probabilidades) - 1)


def _distribuicao(tamanhos, alfa):
    pesos = [n ** alfa for n in tamanhos]
    total = sum(pesos)
    return [w / total for w in pesos]


def _js(p, q):
    def kl(a, b):
        return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)
    m = [(x + y) / 2 for x, y in zip(p, q)]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def alfa_eff_js(tamanhos, traj):
    """Definicao congelada do controlo alfa_eff (fase de finalistas).

    p_bar(i) = (1/T) * soma_t p_{alfa_t}(i), exposicao media temporal
    com peso igual por passo; p_a(i) = n_i**a / soma_j n_j**a, n_i =
    bytes do modulo i de TREINO (tamanhos reais). alfa_eff =
    argmin_a JS(p_bar || p_a), JS em nats, a na grelha
    -1.000,-0.999,...,1.000 (passo 0.001); empate exato fica o menor a.
    Devolve (alfa_eff, js_residual). Nao e condicao do screening:
    e calculado/registo por condicao para a fase de finalistas."""
    p_bar = [0.0] * len(tamanhos)
    for alfa in traj:
        p = _distribuicao(tamanhos, alfa)
        for i, x in enumerate(p):
            p_bar[i] += x / len(traj)
    melhor = min(
        ((_js(p_bar, _distribuicao(tamanhos, a / 1000)), a / 1000)
         for a in range(-1000, 1001)),
    )
    return melhor[1], melhor[0]


def vetores_trajetoria(T=PASSOS):
    """Vetor congelado dos T valores de alfa por condicao dinamica,
    com inicio/fim/media, para conferencia numerica contra a matriz."""
    out = {}
    for c in DINAMICAS:
        traj = trajetoria(c, T)
        out[c["nome"]] = {
            "familia": c["familia"], "parametro": c["parametro"],
            "alfa_inicio": c["a0"], "alfa_fim": c["af"],
            "alfa_medio": sum(traj) / len(traj),
            "valores": traj,
        }
    return out


def selecionar_finalistas(resultados):
    """Regra pre-registada de passagem e desempate (congelada).

    resultados: lista de dicts com condicao/tipo/seed/
    loss_validacao_final, 8 seeds por condicao. Melhor fixo = fixo com
    menor loss media nas 8 seeds. Passa a dinamica com diferenca
    emparelhada media <= -DELTA_MIN contra esse fixo E >=5/8 vitorias
    (loss menor na mesma seed). Se >2 passarem, ordena por diferenca
    emparelhada media ascendente (mais negativa primeiro; empate exato:
    mais vitorias, depois nome) e ficam no maximo 2.
    """
    por_cond = {}
    for r in resultados:
        por_cond.setdefault(r["condicao"], {})[r["seed"]] = r
    fixos = [n for n, d in por_cond.items()
             if next(iter(d.values()))["tipo"] == "fixo"]
    media = lambda n: sum(d["loss_validacao_final"]
                          for d in por_cond[n].values()) / len(por_cond[n])
    melhor_fixo = min(fixos, key=lambda n: (media(n), n))
    aprovadas = []
    for nome, d in por_cond.items():
        if next(iter(d.values()))["tipo"] != "dinamica":
            continue
        difs = [d[s]["loss_validacao_final"]
                - por_cond[melhor_fixo][s]["loss_validacao_final"]
                for s in sorted(d)]
        vitorias = sum(1 for x in difs if x < 0)
        dif_media = sum(difs) / len(difs)
        if dif_media <= -DELTA_MIN and vitorias >= 5:
            aprovadas.append({"condicao": nome,
                              "diferenca_media_vs_melhor_fixo": dif_media,
                              "vitorias": vitorias})
    aprovadas.sort(key=lambda a: (a["diferenca_media_vs_melhor_fixo"],
                                  -a["vitorias"], a["condicao"]))
    return {"melhor_fixo": melhor_fixo,
            "aprovadas_ordenadas": aprovadas,
            "finalistas": [a["condicao"] for a in aprovadas[:2]]}


# ---------------------------------------------------------------- treino
def lote_passo(modulos, nomes, tamanhos, ctx, alfa, u_mod, u_pos,
               contagens, acum, torch):
    """Lote com common random numbers: modulo por CDF inversa do
    uniforme partilhado, posicao pela fracao partilhada."""
    p = _distribuicao(tamanhos, alfa)
    acum["entropia_soma"] += -sum(x * math.log(x) for x in p if x > 0)
    for i, x in enumerate(p):
        acum["p_soma"][i] += x
        acum["log_nunca"][i] += len(u_mod) * math.log1p(-min(x, 1 - 1e-15))
    xs, ys = [], []
    for um, up in zip(u_mod, u_pos):
        i = escolher_por_uniforme(p, um)
        contagens[nomes[i]] += 1
        d = modulos[nomes[i]]
        j = min(int(up * (len(d) - ctx - 1)), len(d) - ctx - 2)
        xs.append(d[j:j + ctx])
        ys.append(d[j + 1:j + ctx + 1])
    return torch.stack(xs), torch.stack(ys)


def treinar(cond, seed, cfg, val, modulos, estado, uniformes, torch, F, base):
    # mesma stream global por condicao: construcao do modelo (depois
    # sobrescrita por estado) nao contamina as condicoes seguintes
    torch.manual_seed(seed)
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    assert next(modelo.parameters()).dtype == torch.float32  # FP32, sem autocast
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95),
    )
    nomes = sorted(modulos["treino"])
    tamanhos = [len(modulos["treino"][n]) for n in nomes]
    contagens = Counter()
    acum = {"entropia_soma": 0.0,
            "p_soma": [0.0] * len(nomes),
            "log_nunca": [0.0] * len(nomes)}
    traj = trajetoria(cond, cfg["passos"])
    assert all(-1.0 <= a <= 1.0 for a in traj), cond["nome"]
    u_mod, u_pos = uniformes  # so leitura: CRN partilhados, sem mutacao
    losses_treino = []
    t0 = time.perf_counter()
    for t in range(cfg["passos"]):
        x, y = lote_passo(modulos["treino"], nomes, tamanhos, cfg["ctx"],
                          traj[t], u_mod[t], u_pos[t], contagens, acum, torch)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item())
        losses_treino.append(loss.item())  # antes do update do passo
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    total = sum(contagens.values()) or 1
    realizadas = sorted(contagens.values(), reverse=True)
    entropia_media = acum["entropia_soma"] / cfg["passos"]
    ae, js_res = alfa_eff_js(tamanhos, traj)
    # exposicao realizada esperada por quartil de tamanho (grupos por
    # ordem de tamanho, 4 grupos de modulos)
    ordem_tam = sorted(range(len(nomes)), key=lambda i: tamanhos[i])
    grupos = [ordem_tam[k * len(nomes) // 4:(k + 1) * len(nomes) // 4]
              for k in range(4)]
    exposicao = [round(sum(acum["p_soma"][i] for i in g) / cfg["passos"], 4)
                 for g in grupos]
    return {
        "condicao": cond["nome"], "tipo": cond["tipo"],
        "familia": cond["familia"], "parametro": cond["parametro"],
        "a0": cond["a0"], "af": cond["af"],
        "alfa_inicio": round(traj[0], 4), "alfa_fim": round(traj[-1], 4),
        "alfa_medio": round(sum(traj) / len(traj), 4),
        "alfa_eff_js": ae, "js_exposicao_residual": round(js_res, 5),
        "seed": seed,
        # primaria: validacao fixa, avaliada so apos o treino, nunca
        # lida por controlador (alfa(t) predeterminado pelo passo)
        "loss_validacao_final": round(v, 4),
        # secundarias congeladas
        "tempo_s": round(dt, 2),
        "throughput_tokens_s": round(
            cfg["passos"] * cfg["batch"] * cfg["ctx"] / dt, 1),
        "loss_treino_media": round(sum(losses_treino) / len(losses_treino), 4),
        "loss_treino_ultimo_passo": round(losses_treino[-1], 4),
        "trajetoria_alfa": traj,
        "entropia_media_nats": round(entropia_media, 4),
        "modulos_efetivos_medio": round(math.exp(entropia_media), 2),
        "distintos_esperados": round(
            sum(1 - math.exp(x) for x in acum["log_nunca"]), 1),
        "modulos_distintos_amostrados": len(contagens),
        "modulos_treino": len(nomes),
        "exposicao_quartis_tamanho": exposicao,
        "top10_realizado": round(sum(realizadas[:10]) / total, 4),
        "sequencias_amostradas": total,
    }


def main():
    import torch
    import torch.nn.functional as F
    import exp0003 as base

    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=PASSOS)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "88"))
    assert seed in SEEDS, f"seed fora da matriz pre-registada: {seed}"
    torch.manual_seed(seed)  # stream de inicializacao
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    condicoes = montar_condicoes()
    ordem = ordem_da_seed(seed, condicoes)
    uniformes = uniformes_da_seed(seed, cfg["passos"], cfg["batch"])
    res = []
    for pos, c in enumerate(ordem):
        r = treinar(c, seed, cfg, val, modulos, estado, uniformes,
                    torch, F, base)
        r["posicao_ordem"] = pos
        res.append(r)
    res.sort(key=lambda r: r["condicao"])
    Path("alfa-passo.json").write_text(json.dumps({
        "experimento": "ALFA-PASSO-SCREENING-MATRIZ-FINAL",
        "cientifico": False, "seed": seed, "delta_min": DELTA_MIN,
        "rng_streams": {"inicializacao": seed, "modulo": seed + 100000,
                        "posicao": seed + 200000, "ordem": seed + 300000},
        "common_random_numbers": True,
        "convencao": "u=(s-1)/(T-1); g(0)=0,g(1)=1; "
                     "alfa(u)=alfa_inicio+(alfa_fim-alfa_inicio)*g(u)",
        "metrica_primaria": "loss_validacao_final (conjunto fixo, "
                            "nunca usado por controlador)",
        "metricas_secundarias": ["tempo_s", "throughput_tokens_s",
                                 "loss_treino_media",
                                 "loss_treino_ultimo_passo"],
        "ordem": "baralhada equilibrada: pares de seeds, impar=inversa "
                 "da par, posicao media 5.0 exata por condicao",
        "desempate": "se >2 passarem (dif. media <=-0.01 e >=5/8 vs "
                     "melhor fixo), ordenar por diferenca emparelhada "
                     "media ascendente e ficar com 2",
        "alfa_eff": "argmin_a JS(p_bar||p_a), p_bar exposicao media "
                    "temporal, grelha -1..1 passo 0.001, JS em nats",
        "ordem_execucao": [c["nome"] for c in ordem],
        "config": cfg, "resultados": res,
    }, indent=2))
    for r in res:
        print(f"{r['condicao']} seed={seed} alfa_medio={r['alfa_medio']} "
              f"alfa_eff={r['alfa_eff_js']} loss={r['loss_validacao_final']} "
              f"tempo={r['tempo_s']}", flush=True)


if __name__ == "__main__":
    main()
