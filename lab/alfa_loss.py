"""Screening Alfa-Loss revisto (preparado, NAO lancado).

Revisao pos-objecao do ChatGPT: o sinal principal NAO e a EMA da loss do
lote (confunde composicao do batch: o controlador muda a amostragem, a
loss do lote muda por dificuldade dos modulos sorteados, e ele reage a
propria sombra). Sinal principal = EMA sobre conjunto de SONDAGEM fixo
so de treino: 32 sequencias ctx=128, estratificadas por quartil de
tamanho de modulo, modulos distintos, manifesto deterministico igual em
todas as seeds/condicoes. Nunca validacao/teste.

Correcoes A-D do ChatGPT fechadas 2026-12-20 (checklist em FREEZE.md):
A) Independencia: encaminhamento deterministico (ordem do manifesto,
   chunks fixos batch=8, eval/no_grad, sem consumir RNG); exposicao fixa
   (cada sequencia 1x por sondagem, 10x no total, todas as condicoes);
   loss por sequencia/modulo agregada com pesos FIXOS 1/32 (1/4 por
   quartil), independentes da distribuicao de treino/alfa; as 32
   sequencias sao RESERVA EXCLUSIVA -- excluidas de todos os batches que
   atualizam pesos, em todas as condicoes (incl. fixos e gemeo de lote),
   por mapeamento deterministico sem rejeicao que preserva o numero/
   tipo/ordem de sorteios RNG do lote original (pareamento intacto).
   Os modulos continuam a treinar noutras sequencias.
B) Sondagens nos passos 0,10,...,90 = 10 sondagens x 4 forwards batch8
   sem gradientes = 40 forwards equivalentes vs 100 passos fwd+bwd
   (~13% de FLOPs extra aproximado). Overhead MEDIDO diretamente em
   execucao: duracao de cada sondagem, tempo_sondagem_s total e fracao
   do tempo registados; tempo_s inclui sondagem. Eficiencia nunca
   ignora este custo (ver confirmacao, correcao D).
C) Dinamica temporal congelada: passos numerados 1..100; EMA inicial =
   loss da sondagem do passo 0; primeiro alfa = clip(formula(EMA)),
   aplicado aos passos 1..10; atualizacao EMA -> formula -> clip do
   alvo -> slew maximo 0.1 aplicado de uma vez; alfa EXATAMENTE
   constante entre sondagens (slew nao e 0.01 gradual por passo).
D) Confirmacao 600 passos: duas comparacoes separadas (qualidade com
   mesmos passos; eficiencia com orcamento tempo/computacao
   equivalente) e fixo SEM sondagem indispensavel -- desenho congelado
   em FREEZE.md/TEORIA.md, nao neste screening.

Matriz: 11 condicoes x seeds novas 96-103 (independentes das 88-95 do
Alfa-Passo) x 100 passos = 88 treinos. 7 sondagem + 1 gemeo de lote
(AL3-LOTE, mesma formula/clip/slew, so muda a fonte: isola a sombra) +
fixos -0.75/-0.5/0.1. AL8 saiu (quase-duplicada de AL3, atraso beta=0.99
dominante). Modelo 21,4M, batch 8, ctx 128, AdamW lr 1e-3 constante sem
scheduler/warmup, betas 0.9/0.95, wd 0.1 matrizes/0 resto, clip grad
1.0, mesma inicializacao e mesmo RNG de amostragem por seed, ordem
rodada. Regra pre-registada: avanca quem tiver diferenca pareada media
<=-0.01 contra o melhor fixo E vencer >=5/8 seeds; desempate/ranking
por diferenca media (maximo 2 finalistas). Screening nao confirma:
confirmacao com seeds novas, 600 passos, yoked replay de seed
independente + fixo igual ao alfa medio + JS de exposicao (ver TEORIA).

Fase 2: REPLAY_JSON=<ficheiro> {"trajetoria":[...]} adiciona REPLAY
yoked open-loop (trajetoria de outra seed, ignora sinais, sondagem so
diagnostico); ALFA_MEDIO=<valor> adiciona fixo igual ao alfa medio.
Requer em lab/: exp0003.py, alfa_confirm.py, controlador_alfa_loss.py.
"""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

import exp0003 as base
from alfa_confirm import metricas_distribuicao, probabilidades
from controlador_alfa_loss import (CONDICOES_SCREENING, ControladorAlfaLoss,
                                   ControladorReplay, ControladorSondagem,
                                   FORWARDS_POR_SONDAGEM,
                                   FORWARDS_SONDAGEM_TOTAL,
                                   PASSOS_SONDAGEM_SCREENING,
                                   SONDAGEM_INTERVALO, SONDAGEM_N,
                                   agregar_loss_sondagem, hash_manifesto,
                                   intervalos_reservados, js_divergencia,
                                   mapear_indice_permitido,
                                   n_posicoes_permitidas,
                                   pesos_fixos_sondagem,
                                   segmentos_inicio_permitido,
                                   selecionar_sondagem)

PARAMS = 21_441_792


def condicoes():
    conds = [(n, s, tr) for n, s, tr in CONDICOES_SCREENING]
    if os.environ.get("ALFA_MEDIO"):
        v = float(os.environ["ALFA_MEDIO"])
        conds.append((f"FIXO-MEDIO-{v}",
                      {"familia": "fixo", "params": {"valor": v},
                       "sinal": "sondagem", "beta_passo": 0.9,
                       "intervalo_sondagem": SONDAGEM_INTERVALO,
                       "clip": [-1.0, 1.0], "slew_por_passo": 0.01,
                       "slew_max_por_atualizacao": 0.1,
                       "alfa_constante_entre_sondagens": True,
                       "beta": 0.9, "k": SONDAGEM_INTERVALO, "slew": 0.01},
                      f"alfa = {v} constante (controlo alfa medio)"))
    return conds


def construir_sondagem(modulos_treino, ctx):
    """Tensores x/y da sondagem + manifesto enriquecido + exclusao.

    SO modulos de treino. Cada item do manifesto ganha peso_fixo (1/32),
    intervalo_reservado [offset, offset+ctx+1) e o numero de posicoes de
    inicio de treino que restam permitidas no modulo. Devolve tambem
    {modulo: (segmentos_permitidos, n_permitidas)} para o lote com
    exclusao (correcao A)."""
    tamanhos = {m: len(d) for m, d in modulos_treino.items()}
    manifesto = selecionar_sondagem(tamanhos, ctx=ctx, n=SONDAGEM_N)
    pesos = pesos_fixos_sondagem(manifesto)
    reservados = intervalos_reservados(manifesto, ctx=ctx)
    exclusao = {}
    for modulo, intervalos in reservados.items():
        segmentos = segmentos_inicio_permitido(
            tamanhos[modulo], intervalos, ctx=ctx)
        n_perm = n_posicoes_permitidas(segmentos)
        assert n_perm > 0, f"{modulo}: reserva esvaziou o modulo"
        exclusao[modulo] = (segmentos, n_perm)
    xs, ys = [], []
    for item, peso in zip(manifesto, pesos):
        d = modulos_treino[item["modulo"]]
        j = item["offset"]
        xs.append(d[j:j + ctx])
        ys.append(d[j + 1:j + ctx + 1])
        item["peso_fixo"] = peso
        item["intervalo_reservado"] = [j, j + ctx + 1]
        item["n_posicoes_treino_permitidas"] = exclusao[item["modulo"]][1]
    return torch.stack(xs), torch.stack(ys), manifesto, exclusao


@torch.no_grad()
def avaliar_sondagem(modelo, sx, sy, batch, pesos):
    """Loss da sondagem com encaminhamento deterministico (correcao A):
    sequencias sempre na ordem do manifesto, chunks fixos de `batch`,
    eval/no_grad, sem consumir RNG. Loss por sequencia (media dos ctx
    tokens-alvo) agregada com os pesos FIXOS dados. Devolve
    (loss_agregada, perdas_por_sequencia na ordem do manifesto)."""
    modelo.eval()
    perdas = []
    for i in range(0, len(sx), batch):
        logits = modelo(sx[i:i + batch])
        por_token = F.cross_entropy(
            logits.view(-1, 256), sy[i:i + batch].view(-1),
            reduction="none").view(len(sx[i:i + batch]), -1)
        perdas.extend(por_token.mean(dim=1).tolist())
    modelo.train()
    return agregar_loss_sondagem(perdas, pesos), perdas


def lote_com_exclusao(modulos, batch, ctx, ger, alfa, contagens, exclusao):
    """Lote de treino identico ao lote original, exceto: posicoes que
    sobrepoem uma sequencia reservada da sondagem sao excluidas.

    Pareamento/RNG preservados: exatamente os mesmos sorteios, na mesma
    ordem (1 multinomial de modulos + 1 randint por sequencia); o randint
    sorteia u uniforme em [0, n_permitidas) e mapear_indice_permitido
    converte para a u-esima posicao permitida -- sem rejeicao, sem
    sorteios extra. Modulos sem reserva: n_permitidas = len-ctx-1 e o
    mapeamento e a identidade, ou seja, lote byte a byte igual ao
    original. Modulos reservados continuam a treinar noutras sequencias."""
    nomes, p = probabilidades(modulos, alfa)
    esc = torch.multinomial(p, batch, replacement=True, generator=ger)
    xs, ys = [], []
    for i in esc.tolist():
        nome = nomes[i]
        contagens[nome] += 1
        d = modulos[nome]
        if nome in exclusao:
            segmentos, n_perm = exclusao[nome]
            u = int(torch.randint(n_perm, (1,), generator=ger))
            j = mapear_indice_permitido(u, segmentos)
        else:
            j = int(torch.randint(len(d) - ctx - 1, (1,), generator=ger))
        xs.append(d[j:j + ctx])
        ys.append(d[j + 1:j + ctx + 1])
    return torch.stack(xs), torch.stack(ys)


def treinar(nome, spec, transformacao, seed, cfg, val, modulos, estado,
            sondagem, trajetoria=None):
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95),
    )
    sx, sy, manifesto, exclusao = sondagem
    pesos = pesos_fixos_sondagem(manifesto)
    sinal = "replay" if trajetoria is not None else spec.get("sinal", "sondagem")
    if trajetoria is not None:
        ctrl = ControladorReplay(trajetoria)
    elif sinal == "lote":
        ctrl = ControladorAlfaLoss(spec)      # gemeo: EMA do lote
    else:
        ctrl = ControladorSondagem(spec)      # principal + fixos
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    log, log_sondagens = [], []
    tempo_sondagem = 0.0
    t0 = time.perf_counter()

    def sondar(passos_concluidos):
        # Correcao B: overhead medido diretamente, sondagem a sondagem.
        nonlocal tempo_sondagem
        ts = time.perf_counter()
        loss_s, perdas = avaliar_sondagem(modelo, sx, sy, cfg["batch"], pesos)
        duracao = time.perf_counter() - ts
        tempo_sondagem += duracao
        alfa_antes = ctrl.alfa
        ema_antes = getattr(ctrl, "ema", None)
        if trajetoria is not None:
            pass  # yoked: sondagem so diagnostico, alfa vem da trajetoria
        elif sinal == "lote":
            pass  # gemeo: sondagem so diagnostico, alfa vem do lote
        elif passos_concluidos == 0:
            ctrl.inicializar(loss_s)          # EMA inicial = esta loss
        else:
            ctrl.observar_sondagem(loss_s, passos=SONDAGEM_INTERVALO)
        log_sondagens.append({
            "passos_concluidos": passos_concluidos,
            "duracao_s": round(duracao, 4),
            "n_sequencias": len(manifesto),
            "n_forwards": FORWARDS_POR_SONDAGEM,
            "loss_sondagem": round(loss_s, 6),
            # loss por modulo (1 sequencia/modulo), pesos fixos 1/32:
            "loss_por_modulo": {item["modulo"]: round(perda, 6)
                                for item, perda in zip(manifesto, perdas)},
            "ema_antes": None if ema_antes is None else round(ema_antes, 6),
            "ema_depois": (None if getattr(ctrl, "ema", None) is None
                           else round(ctrl.ema, 6)),
            "alfa_antes": round(alfa_antes, 6),
            "alfa_depois": round(ctrl.alfa, 6),
            "delta_alfa": round(ctrl.alfa - alfa_antes, 6),
        })

    # Dinamica congelada (C): sondagem passo 0 antes do passo de treino 1;
    # sondagens apos concluir 10,20,...,90; sem sondagem apos o passo 100.
    sondar(0)
    for t in range(cfg["passos"]):
        alfa_t = ctrl.alfa
        x, y = lote_com_exclusao(modulos["treino"], cfg["batch"], cfg["ctx"],
                                 ger, alfa_t, contagens, exclusao)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        valor = loss.item()
        assert math.isfinite(valor), f"{nome} passo {t}: loss nao finita"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if sinal == "lote":
            ctrl.observar(valor)  # gemeo de lote; validacao nunca controla
        elif trajetoria is not None:
            ctrl.observar(valor)  # yoked: avanca t/EMA diagnostica, alfa da trajetoria
        log.append({"passo": t + 1, "alfa": round(alfa_t, 6),
                    "loss_lote": round(valor, 6),
                    "ema_sinal": (None if getattr(ctrl, "ema", None) is None
                                  else round(ctrl.ema, 6))})
        if (t + 1) % SONDAGEM_INTERVALO == 0 and t + 1 < cfg["passos"]:
            sondar(t + 1)
    dt = time.perf_counter() - t0
    passos_sondados = [e["passos_concluidos"] for e in log_sondagens]
    assert passos_sondados == list(PASSOS_SONDAGEM_SCREENING), passos_sondados
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    alfas = [e["alfa"] for e in log]
    alfa_medio = sum(alfas) / len(alfas)
    tamanhos = {m: len(d) for m, d in modulos["treino"].items()}
    return {
        "condicao": nome, "spec": spec, "transformacao": transformacao,
        "sinal": sinal, "seed": seed,
        "loss_validacao_final": round(v, 4),
        "tempo_s": round(dt, 2),
        "tempo_sondagem_s": round(tempo_sondagem, 2),
        "tempo_sem_sondagem_s": round(dt - tempo_sondagem, 2),
        # overhead medido (correcao B): eficiencia nunca ignora este custo
        "fracao_tempo_sondagem": round(tempo_sondagem / dt, 4),
        "overhead_sondagem_sobre_treino": round(
            tempo_sondagem / (dt - tempo_sondagem), 4),
        "n_sondagens": len(log_sondagens),
        "passos_sondagem": passos_sondados,
        "forwards_sondagem_total": FORWARDS_SONDAGEM_TOTAL,
        "sequencias_reservadas_excluidas_do_treino": len(manifesto),
        "alfa_medio": round(alfa_medio, 4),
        "alfa_min": round(min(alfas), 4), "alfa_max": round(max(alfas), 4),
        "alfa_final": alfas[-1],
        "variacao_total_alfa": round(
            sum(abs(b - a) for a, b in zip(alfas, alfas[1:])), 4),
        "fracao_regiao_boa": round(
            sum(1 for a in alfas if -0.75 <= a <= 0.1) / len(alfas), 4),
        "exposicao_js_vs_fixo_-0.5": round(
            js_divergencia(contagens, tamanhos, -0.5), 4),
        "exposicao_js_vs_fixo_0.1": round(
            js_divergencia(contagens, tamanhos, 0.1), 4),
        "contagens_modulos": dict(sorted(contagens.items())),
        **metricas_distribuicao(modulos["treino"], alfa_medio, contagens),
        "trajetoria_alfa": alfas,
        "log_sondagens": log_sondagens,
        "log_passos": log,
    }


def main():
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=100)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "96"))
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    sondagem = construir_sondagem(modulos["treino"], cfg["ctx"])
    manifesto = sondagem[2]

    conds = condicoes()
    assert len(conds) == 11 or os.environ.get("ALFA_MEDIO"), len(conds)
    rot = seed % len(conds)
    ordem = conds[rot:] + conds[:rot]
    res = [treinar(n, s, tr, seed, cfg, val, modulos, estado, sondagem)
           for n, s, tr in ordem]

    if os.environ.get("REPLAY_JSON"):
        dados = json.loads(Path(os.environ["REPLAY_JSON"]).read_text())
        traj = dados["trajetoria"]
        res.append(treinar("REPLAY-yoked-open-loop", {"familia": "replay"},
                           "alfa(t) de outra seed, ignora sinais",
                           seed, cfg, val, modulos, estado, sondagem,
                           trajetoria=traj))

    Path("alfa-loss.json").write_text(json.dumps({
        "experimento": "ALFA-LOSS-SONDAGEM-SCREENING", "cientifico": False,
        "seed": seed, "ordem_execucao": [n for n, _, _ in ordem],
        "config": cfg,
        "sondagem": {"n_sequencias": SONDAGEM_N, "ctx": cfg["ctx"],
                     "intervalo_passos": SONDAGEM_INTERVALO,
                     "passos_sondagem": list(PASSOS_SONDAGEM_SCREENING),
                     "n_sondagens": len(PASSOS_SONDAGEM_SCREENING),
                     "forwards_por_sondagem": FORWARDS_POR_SONDAGEM,
                     "forwards_total": FORWARDS_SONDAGEM_TOTAL,
                     "fonte": "so treino, estratificada por quartil de "
                              "tamanho de modulo, modulos distintos, "
                              "tamanho>=4*(ctx+1) para a reserva nao "
                              "esvaziar o modulo",
                     "independencia": "encaminhamento deterministico na "
                              "ordem do manifesto, chunks fixos batch=8, "
                              "eval/no_grad, sem RNG; exposicao fixa 1x "
                              "por sondagem; agregacao pesos fixos 1/32 "
                              "(1/4 por quartil); 32 sequencias em reserva "
                              "exclusiva, excluidas de todos os batches "
                              "que atualizam pesos (mapeamento sem "
                              "rejeicao, RNG pareado); modulos continuam "
                              "a treinar noutras sequencias",
                     "dinamica": "EMA inicial = loss sondagem passo 0; "
                              "primeiro alfa aplicado aos passos 1..10; "
                              "atualizacao EMA->formula->clip->slew "
                              "maximo 0.1 de uma vez; alfa constante "
                              "entre sondagens",
                     "hash_manifesto": hash_manifesto(manifesto),
                     "manifesto": manifesto},
        "confirmacao_600": "desenho congelado em FREEZE.md: comparacao "
                     "qualidade mesmos 600 passos E comparacao eficiencia "
                     "orcamento tempo/computacao equivalente, fixo SEM "
                     "sondagem indispensavel; screening nao confirma",
        "regra_avanco": "diferenca pareada media <=-0.01 vs melhor fixo "
                        "E >=5/8 seeds; ranking por diferenca media; "
                        "maximo 2 finalistas; screening nao confirma",
        "resultados": res,
    }, indent=2))
    for r in res:
        print(f"{r['condicao']} seed={seed} loss={r['loss_validacao_final']} "
              f"tempo={r['tempo_s']} (sondagem {r['tempo_sondagem_s']}) "
              f"alfa_medio={r['alfa_medio']} "
              f"alfa[{r['alfa_min']},{r['alfa_max']}]", flush=True)


if __name__ == "__main__":
    main()
