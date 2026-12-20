"""Controlador Alfa-Loss (puro, sem torch): alfa como funcao da loss de treino.

Teoria do hugi (2026-12-20): x = loss na conta do alfa, incluindo a versao
segura alfa = -1 + 1/(1+x). Aqui x deriva da EMA da loss DO LOTE de treino.
A loss de validacao NUNCA entra no controlador: isso contaminaria a avaliacao
(o controlador estaria a otimizar contra o conjunto que mede o resultado).

Convencoes (identicas na simulacao e no screening):
- EMA inicial = ln(256) = 5.545177 (loss de um modelo uniforme sobre 256
  bytes), porque no passo 0 ainda nao existe loss observada. alfa_0 sai da
  formula aplicada a essa EMA inicial, ja clipado.
- No passo t amostra-se com alfa_t; observa-se a loss do lote; a EMA atualiza
  (beta=0 => EMA = loss do lote, sem memoria); alfa so e recalculado a cada
  k passos (k=1 ou 10), senao mantem-se.
- Clip [alfa_min, alfa_max] aplicado sempre ao alvo.
- Limite de velocidade (slew): |alfa_novo - alfa_antigo| <= slew * k por
  atualizacao (slew por passo). slew=None desliga o limite.
"""
import math

EMA_INICIAL = math.log(256)  # 5.545177...
EPS = 1e-9


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def alfa_alvo(spec, ema):
    """Alfa alvo (antes de clip/slew) para uma EMA de loss dada."""
    fam = spec["familia"]
    p = spec.get("params", {})
    if fam == "fixo":
        return p["valor"]
    if fam == "literal_raw":            # -5 + 0.1/loss, literal do hugi
        return -5.0 + 0.1 / max(ema, EPS)
    if fam == "literal_excess":         # -5 + 0.1/(loss-2.5)
        return -5.0 + 0.1 / max(ema - p.get("L_ref", 2.5), 0.01)
    if fam == "literal_inv":            # -5 + 0.1*loss (x = 1/loss)
        return -5.0 + 0.1 * ema
    if fam == "racional_bruta_neg":     # segura: -1 + 1/(1+s*loss); s=1 exata
        return -1.0 + 1.0 / (1.0 + p["s"] * max(ema, 0.0))
    if fam == "racional_bruta_pos":     # segura invertida: -1 + 1/(1+s/loss)
        return -1.0 + 1.0 / (1.0 + p["s"] / max(ema, EPS))
    if fam == "racional_neg":           # loss alta -> alfa mais negativo
        x = p["s"] * max(ema - p["L_ref"], 0.0)
        return -1.0 + 1.0 / (1.0 + x)
    if fam == "racional_pos":           # loss alta -> alfa mais positivo
        x = p["s"] * max(p["L_hi"] - ema, 0.0)
        return -1.0 + 1.0 / (1.0 + x)
    if fam == "linear":                 # c0 + c1*(ema-L_ref), clip depois
        return p["c0"] + p["c1"] * (ema - p["L_ref"])
    raise ValueError(f"familia desconhecida: {fam}")


def direcao(spec):
    """'neg' se loss alta empurra alfa para baixo, 'pos' o contrario."""
    fam = spec["familia"]
    if fam in ("racional_neg", "racional_bruta_neg"):
        return "neg"
    if fam in ("racional_pos", "racional_bruta_pos"):
        return "pos"
    if fam == "linear":
        return "neg" if spec["params"]["c1"] < 0 else "pos"
    if fam.startswith("literal"):
        return "literal"
    return "fixo"


class ControladorAlfaLoss:
    """Controlador fechado: alfa_t depende da EMA da loss de treino passada."""

    def __init__(self, spec, ema_inicial=EMA_INICIAL):
        self.spec = spec
        self.beta = spec.get("beta", 0.9)
        self.k = spec.get("k", 1)
        self.lo, self.hi = spec.get("clip", [-1.0, 1.0])
        self.slew = spec.get("slew")  # por passo; None = sem limite
        self.ema = ema_inicial
        self.alfa = _clip(alfa_alvo(spec, self.ema), self.lo, self.hi)
        self.t = 0

    def observar(self, loss_lote):
        """Regista a loss do lote do passo t e devolve alfa para t+1."""
        if not math.isfinite(loss_lote):
            raise ValueError(f"loss nao finita: {loss_lote}")
        self.ema = self.beta * self.ema + (1.0 - self.beta) * loss_lote
        self.t += 1
        if self.t % self.k == 0:
            alvo = _clip(alfa_alvo(self.spec, self.ema), self.lo, self.hi)
            if self.slew is not None:
                teto = self.slew * self.k
                alvo = self.alfa + _clip(alvo - self.alfa, -teto, teto)
            self.alfa = alvo
        return self.alfa


class ControladorReplay:
    """Controlo open-loop: reproduz uma trajetoria alfa(t) gravada, ignorando
    a loss. Separa efeito do feedback do efeito da trajetoria (ver TEORIA.md).
    Modos: mesma seed (sanidade: deve reproduzir o closed-loop), seed cruzada
    (trajetoria de outra seed), invertida no tempo, baralhada."""

    def __init__(self, trajetoria):
        if not trajetoria:
            raise ValueError("trajetoria vazia")
        self.trajetoria = list(trajetoria)
        self.t = 0
        self.ema = EMA_INICIAL  # so para log uniforme; nao controla nada

    @property
    def alfa(self):
        return self.trajetoria[min(self.t, len(self.trajetoria) - 1)]

    def observar(self, loss_lote):
        # EMA apenas registada para comparacao; nao influencia alfa.
        self.ema = 0.9 * self.ema + 0.1 * loss_lote
        self.t += 1
        return self.alfa


# ---------------------------------------------------------------------------
# Revisao 2026-12-20 (objecao do ChatGPT): sinal principal = SONDAGEM fixa
# de treino, nao EMA do lote. EMA do lote confunde composicao do batch:
# o controlador muda a amostragem -> loss do lote muda porque os modulos
# sao mais dificeis/faceis -> reage a propria sombra. A sondagem tem
# composicao fixa (32 sequencias so de treino, estratificadas por quartil
# de tamanho de modulo, modulos distintos), avaliada sem gradientes a cada
# 10 passos (+ passo 0, warm-up). Nunca validacao/teste.
# Correcoes A-D do ChatGPT fechadas 2026-12-20 (ver FREEZE.md): reserva
# exclusiva das 32 sequencias (excluidas dos batches que atualizam pesos),
# encaminhamento deterministico, exposicao fixa, agregacao com pesos fixos,
# dinamica temporal congelada, overhead medido e contabilizado.
# Canal residual declarado (nao eliminado): os MODULOS da sondagem
# continuam a treinar noutras sequencias, e alfa muda a frequencia com que
# sao treinados -- a loss da sondagem nao e 100% exogena ao nivel do
# modulo. A memorizacao da sequencia exata esta eliminada pela reserva;
# o residual fica medido via contagens/JS de exposicao no JSON.
# ---------------------------------------------------------------------------
import hashlib, json, random

SONDAGEM_N = 32
SONDAGEM_INTERVALO = 10
SONDAGEM_SEED = 20261220
SLEW_GLOBAL_POR_PASSO = 0.01
# Dinamica temporal CONGELADA (correcao C, 2026-12-20): passos de treino
# numerados 1..100. Sondagem no passo 0 (antes do passo 1) e apos concluir
# 10,20,...,90 passos: 10 sondagens. O primeiro alfa (da EMA inicial =
# loss da sondagem do passo 0) aplica-se aos passos 1..10; cada atualizacao
# aplica-se aos 10 passos seguintes. Sem sondagem apos o passo 100 (nao
# afetaria treino nenhum). O slew NAO e gradual 0.01/passo: e um orcamento
# de 0.01*10 aplicado de uma vez na atualizacao, |delta alfa| <= 0.1 por
# atualizacao, e alfa e EXATAMENTE constante entre sondagens.
PASSOS_SONDAGEM_SCREENING = tuple(range(0, 100, SONDAGEM_INTERVALO))
N_SONDAGENS_SCREENING = len(PASSOS_SONDAGEM_SCREENING)          # 10
FORWARDS_POR_SONDAGEM = SONDAGEM_N // 8                        # 4 (batch 8)
FORWARDS_SONDAGEM_TOTAL = N_SONDAGENS_SCREENING * FORWARDS_POR_SONDAGEM  # 40
SLEW_MAX_POR_ATUALIZACAO = SLEW_GLOBAL_POR_PASSO * SONDAGEM_INTERVALO    # 0.1


def beta_sondagem_de(beta_passo, intervalo=SONDAGEM_INTERVALO):
    """Mesma constante de tempo: beta por sondagem = beta_passo^intervalo.
    beta_passo=0.9 -> 0.3487; 0.99 -> 0.9044 (atraso dominante em 100
    passos: condicoes beta=0.99 sao quase open-loop, ver TEORIA.md)."""
    return 0.0 if beta_passo == 0 else beta_passo ** intervalo


def selecionar_sondagem(tamanhos, ctx=128, n=SONDAGEM_N, seed=SONDAGEM_SEED):
    """Manifesto deterministico da sondagem (puro, sem torch).

    tamanhos: {modulo_treino: n_bytes}. Estratifica modulos por quartil de
    tamanho, n/4 sequencias por quartil, modulos distintos, escolha dentro
    do quartil com probabilidade ~ sqrt(tamanho), offset uniforme.
    Mesmo manifesto em todas as seeds/condicoes/jobs (corpus com hash fixo).

    Correcao A (reserva exclusiva): a sequencia reservada [offset,
    offset+ctx+1) fica EXCLUIDA dos batches que atualizam pesos (ver
    segmentos_inicio_permitido). Para o modulo continuar a treinar noutras
    sequencias, so sao elegiveis modulos com tamanho >= 4*(ctx+1): com
    ctx=128, tamanho>=516 garante >=130 posicoes de inicio permitidas
    qualquer que seja o offset (total de inicios tamanho-ctx-1>=387,
    inicios proibidos <=2*ctx+1=257). Os quartis definem-se sobre todos
    os modulos de treino; a elegibilidade filtra dentro de cada quartil.
    """
    nomes = sorted(tamanhos, key=lambda m: (tamanhos[m], m))
    nomes = [m for m in nomes if tamanhos[m] > ctx + 1]
    if len(nomes) < n:
        raise ValueError("modulos de treino insuficientes para a sondagem")
    tamanho_minimo_reserva = 4 * (ctx + 1)
    rng = random.Random(seed)
    por_quartil = n // 4
    manifesto, usados = [], set()
    for q in range(4):
        grupo = [m for m in nomes[q * len(nomes) // 4:(q + 1) * len(nomes) // 4]
                 if tamanhos[m] >= tamanho_minimo_reserva]
        if len(grupo) < por_quartil:
            raise ValueError(
                f"quartil {q}: modulos elegiveis para reserva insuficientes")
        pesos = [math.sqrt(tamanhos[m]) for m in grupo]
        escolhidos = []
        while len(escolhidos) < por_quartil:
            m = rng.choices(grupo, weights=pesos, k=1)[0]
            if m in usados:
                continue
            usados.add(m)
            escolhidos.append(m)
        for m in escolhidos:
            offset = rng.randrange(tamanhos[m] - ctx - 1)
            manifesto.append({"modulo": m, "offset": offset,
                              "tamanho": tamanhos[m], "quartil": q})
    return manifesto


def hash_manifesto(manifesto):
    return hashlib.sha256(json.dumps(
        manifesto, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Correcao A: independencia da sondagem.
# - Encaminhamento deterministico: sequencias avaliadas sempre na ordem do
#   manifesto, em chunks fixos de batch=8, eval/no_grad, sem consumir RNG.
# - Exposicao fixa: cada sequencia e avaliada exatamente 1x por sondagem
#   (10x no screening), igual em todas as condicoes.
# - Agregacao com pesos FIXOS independentes da distribuicao de treino/alfa:
#   peso 1/32 por sequencia (= 1/4 por quartil, 8 sequencias cada).
# - Reserva exclusiva: as 32 sequencias nunca entram em batches que
#   atualizam pesos; os modulos continuam a treinar noutras sequencias.
# ---------------------------------------------------------------------------

def pesos_fixos_sondagem(manifesto):
    """Pesos de agregacao congelados: 1/n por sequencia, independentes de
    alfa, da distribuicao de treino e da loss observada."""
    n = len(manifesto)
    return [1.0 / n] * n


def agregar_loss_sondagem(perdas_por_sequencia, pesos):
    """Loss da sondagem = soma(peso_i * loss_i), pesos fixos (ver acima).
    loss_i = cross-entropy media dos ctx tokens-alvo da sequencia i."""
    if len(perdas_por_sequencia) != len(pesos):
        raise ValueError("perdas e pesos com comprimentos diferentes")
    if not all(math.isfinite(p) for p in perdas_por_sequencia):
        raise ValueError("loss de sondagem nao finita")
    return sum(p * w for p, w in zip(perdas_por_sequencia, pesos))


def intervalos_reservados(manifesto, ctx=128):
    """{modulo: [(inicio, fim_exclusivo)]} das sequencias reservadas.
    A sequencia ocupa [offset, offset+ctx+1): ctx entradas + alvo final."""
    reservados = {}
    for item in manifesto:
        reservados.setdefault(item["modulo"], []).append(
            (item["offset"], item["offset"] + ctx + 1))
    return reservados


def segmentos_inicio_permitido(tamanho, intervalos_modulo, ctx=128):
    """Segmentos [a, b) de posicoes de inicio j permitidas para treino.

    j varia em [0, tamanho-ctx-1) (convencao do lote original). A janela
    de treino [j, j+ctx+1) tem de ser disjunta de cada intervalo reservado
    [ini, fim): j+ctx+1 <= ini ou j >= fim. Sem intervalos reservados o
    resultado e [(0, tamanho-ctx-1)], identico ao lote original."""
    segmentos = [(0, tamanho - ctx - 1)]
    for ini, fim in sorted(intervalos_modulo or []):
        novos = []
        for a, b in segmentos:
            # j <= ini-(ctx+1)  ->  [a, min(b, ini-ctx))
            if a < min(b, ini - ctx):
                novos.append((a, min(b, ini - ctx)))
            # j >= fim  ->  [max(a, fim), b)
            if max(a, fim) < b:
                novos.append((max(a, fim), b))
        segmentos = novos
    return [(a, b) for a, b in segmentos if b > a]


def n_posicoes_permitidas(segmentos):
    return sum(b - a for a, b in segmentos)


def mapear_indice_permitido(u, segmentos):
    """u-esima posicao permitida (0-indexada). Mapeamento deterministico:
    sortear u uniforme em [0, n_permitidas) da offset uniforme sobre as
    posicoes permitidas SEM rejeicao -- o numero/tipo/ordem de sorteios
    RNG por batch e identico ao lote original (1 multinomial + batch
    randint), logo o pareamento de RNG entre condicoes nao quebra. Para
    modulos sem reserva, u mapeia para si proprio (identidade)."""
    if u < 0:
        raise ValueError(f"indice negativo: {u}")
    for a, b in segmentos:
        if u < b - a:
            return a + u
        u -= b - a
    raise ValueError("indice fora das posicoes permitidas")


def js_divergencia(contagens, tamanhos, alfa_ref):
    """Divergencia Jensen-Shannon (bits, 0..1) entre a exposicao realizada
    por modulo e a distribuicao esperada P(m) ~ tamanho^alfa_ref.
    Para finalistas: exposicao comparavel entre closed-loop/yoked/fixo."""
    nomes = sorted(tamanhos)
    total = sum(contagens.get(m, 0) for m in nomes) or 1
    pesos = {m: tamanhos[m] ** alfa_ref for m in nomes}
    soma = sum(pesos.values())
    js = 0.0
    for m in nomes:
        p = contagens.get(m, 0) / total
        q = pesos[m] / soma
        meio = 0.5 * (p + q)
        if p > 0:
            js += 0.5 * p * math.log2(p / meio)
        if q > 0:
            js += 0.5 * q * math.log2(q / meio)
    return js


def _spec_sondagem(familia, params, beta_passo, clip):
    return {"familia": familia, "params": params, "sinal": "sondagem",
            "beta_passo": beta_passo,
            "beta_sondagem": round(beta_sondagem_de(beta_passo), 6),
            "intervalo_sondagem": SONDAGEM_INTERVALO,
            "clip": list(clip), "slew_por_passo": SLEW_GLOBAL_POR_PASSO,
            # dinamica congelada (correcao C): slew aplicado de uma vez na
            # atualizacao, alfa constante entre sondagens:
            "slew_max_por_atualizacao": SLEW_MAX_POR_ATUALIZACAO,
            "alfa_constante_entre_sondagens": True,
            # campos legados (simulacao antiga / lote):
            "beta": beta_passo, "k": SONDAGEM_INTERVALO,
            "slew": SLEW_GLOBAL_POR_PASSO}


# Matriz final screening: 7 sondagem + 1 gemeo de lote + 3 fixos = 11.
# AL8 (racional pos lenta beta=0.99) saiu: trajetoria quase duplicada de
# AL3 na re-simulacao e atraso dominante; variante responsiva fica para
# fase 2 se a familia pos ganhar. AL3-lote e o unico gemeo de lote:
# formula/clip/slew identicos a AL3, so muda a fonte do sinal -- isola
# diretamente a objecao da sombra; se empatar com AL3, o lote (sem custo
# de sondagem) volta a ser opcao legitima.
CONDICOES_SCREENING = [
    ("AL1-segura-exata-sondagem",
     _spec_sondagem("racional_bruta_neg", {"s": 1.0}, 0.9, (-1.0, 1.0)),
     "alfa = clip(-1 + 1/(1+EMA_sond), -1, 1)"),
    ("AL2-racional-neg-sondagem",
     _spec_sondagem("racional_neg", {"s": 0.5, "L_ref": 3.0}, 0.0, (-1.0, 1.0)),
     "alfa = clip(-1 + 1/(1+0.5*max(EMA_sond-3,0)), -1, 1)"),
    ("AL3-racional-pos-sondagem",
     _spec_sondagem("racional_pos", {"s": 0.5, "L_hi": 5.5}, 0.9, (-1.0, 1.0)),
     "alfa = clip(-1 + 1/(1+0.5*max(5.5-EMA_sond,0)), -1, 1)"),
    ("AL3-racional-pos-LOTE",
     {"familia": "racional_pos", "params": {"s": 0.5, "L_hi": 5.5},
      "sinal": "lote", "beta": 0.9, "k": 1, "clip": [-1.0, 1.0],
      "slew": SLEW_GLOBAL_POR_PASSO},
     "alfa = clip(-1 + 1/(1+0.5*max(5.5-EMA_lote,0)), -1, 1); "
     "EMA_lote beta=0.9 por passo, k=1"),
    ("AL4-linear-neg-sondagem",
     _spec_sondagem("linear", {"c0": 0.0, "c1": -0.25, "L_ref": 4.0},
                    0.99, (-1.0, 1.0)),
     "alfa = clip(0 - 0.25*(EMA_sond-4), -1, 1)"),
    ("AL5-linear-pos-sondagem",
     _spec_sondagem("linear", {"c0": -0.5, "c1": 0.1, "L_ref": 3.0},
                    0.9, (-1.0, 1.0)),
     "alfa = clip(-0.5 + 0.1*(EMA_sond-3), -1, 1)"),
    ("AL6-linear-neg-clip-sondagem",
     _spec_sondagem("linear", {"c0": 0.0, "c1": -0.1, "L_ref": 3.0},
                    0.9, (-0.75, 0.1)),
     "alfa = clip(0 - 0.1*(EMA_sond-3), -0.75, 0.1)"),
    ("AL7-linear-pos-clip-sondagem",
     _spec_sondagem("linear", {"c0": -0.75, "c1": 0.25, "L_ref": 3.0},
                    0.99, (-0.75, 0.1)),
     "alfa = clip(-0.75 + 0.25*(EMA_sond-3), -0.75, 0.1)"),
] + [
    (f"FIXO-{v}",
     {"familia": "fixo", "params": {"valor": v}, "sinal": "sondagem",
      "beta_passo": 0.9, "beta_sondagem": round(beta_sondagem_de(0.9), 6),
      "intervalo_sondagem": SONDAGEM_INTERVALO, "clip": [-1.0, 1.0],
      "slew_por_passo": SLEW_GLOBAL_POR_PASSO,
      "slew_max_por_atualizacao": SLEW_MAX_POR_ATUALIZACAO,
      "alfa_constante_entre_sondagens": True, "beta": 0.9,
      "k": SONDAGEM_INTERVALO, "slew": SLEW_GLOBAL_POR_PASSO},
     f"alfa = {v} constante (sondagem so diagnostico, nao controla)")
    for v in (-0.75, -0.5, 0.1)
]


class ControladorSondagem:
    """Controlador principal revisto: alfa so muda nas sondagens.

    Dinamica temporal CONGELADA (correcao C):
    - Valor inicial da EMA = loss da sondagem do passo 0 (antes do passo
      de treino 1), NAO ln(256). Primeiro alfa = clip(formula(EMA_inicial)),
      sem slew (nao ha alfa anterior), aplicado aos passos 1..10.
    - Sondagens apos concluir 10,20,...,90 passos (10 no total com a do
      passo 0); cada atualizacao aplica-se aos 10 passos seguintes.
    - Formula de atualizacao, nesta ordem exata:
        EMA_nova = beta_sondagem*EMA_antiga
                   + (1-beta_sondagem)*loss_sondagem
        alvo     = clip(formula(EMA_nova), clip_min, clip_max)
        alfa_novo = alfa_antigo + clip(alvo-alfa_antigo, -0.1, +0.1)
      (clip do alvo ANTES do slew; slew = orcamento 0.01*10 aplicado de
      uma vez, maximo 0.1 por atualizacao -- nao e 0.01 gradual por passo.)
    - Entre sondagens alfa e EXATAMENTE constante (variacao zero).
    Familia 'fixo': EMA diagnostica com a mesma formula, alfa nunca muda."""

    def __init__(self, spec):
        self.spec = spec
        self.intervalo = spec.get("intervalo_sondagem", SONDAGEM_INTERVALO)
        self.beta_sondagem = spec.get(
            "beta_sondagem",
            beta_sondagem_de(spec.get("beta_passo", spec.get("beta", 0.9)),
                             self.intervalo))
        self.lo, self.hi = spec.get("clip", [-1.0, 1.0])
        self.slew_por_passo = spec.get("slew_por_passo",
                                       SLEW_GLOBAL_POR_PASSO)
        self.ema = None
        self.alfa = _clip(alfa_alvo(spec, EMA_INICIAL), self.lo, self.hi)
        self.n_sondagens = 0

    def inicializar(self, loss_sondagem):
        if not math.isfinite(loss_sondagem):
            raise ValueError(f"loss sondagem nao finita: {loss_sondagem}")
        self.ema = loss_sondagem
        self.alfa = _clip(alfa_alvo(self.spec, self.ema), self.lo, self.hi)
        self.n_sondagens = 1
        return self.alfa

    def observar_sondagem(self, loss_sondagem, passos=None):
        if self.ema is None:
            return self.inicializar(loss_sondagem)
        if not math.isfinite(loss_sondagem):
            raise ValueError(f"loss sondagem nao finita: {loss_sondagem}")
        passos = self.intervalo if passos is None else passos
        b = self.beta_sondagem
        self.ema = b * self.ema + (1.0 - b) * loss_sondagem
        alvo = _clip(alfa_alvo(self.spec, self.ema), self.lo, self.hi)
        teto = self.slew_por_passo * passos
        self.alfa = self.alfa + _clip(alvo - self.alfa, -teto, teto)
        self.n_sondagens += 1
        return self.alfa
