"""Politicas de amostragem F1/F3/F5/F7 — funcoes puras (so stdlib).

Congelado em FREEZE.md (2026-12-20). Nenhuma funcao aqui ve validacao,
teste, futuro ou verdade latente: entradas sao tamanhos dos modulos de
TREINO, novidade calculada so do treino, contagens de sequencias ja
amostradas e, na F7, losses de treino de passos anteriores ao corrente.

Notacao: i = modulo (ordem fixa = nomes ordenados), B_i = bytes de treino,
n_i = sequencias ja amostradas do modulo i ANTES do passo corrente,
s = sum(n_i), M = numero de modulos, ctx = 128.
"""
import hashlib
import json
import math
from collections import Counter

CTX = 128
ALFA_BASE = -0.5
F5_PESOS = (0.5, 0.5, 0.5)       # (divida, novidade, saturacao)
F5_PISO_SCORE = 0.05
F3_LAMBDA = 1.0
F3_LIMIAR_EXPOSICAO = 1.0        # r_i >= 1 dispara a guarda
F1_BETA = 1.0
F7_TEMP = 0.5                    # exato, pre-registado; nao perseguir 0.25
F7_EPS_EXPLORACAO = 0.10
F7_EMA = 0.3
F7_K0 = 4.0                      # pseudo-sequencias de encolhimento p/ global
F7_PRIOR_GLOBAL = math.log(256)  # loss de um modelo uniforme byte-level


CONSTANTES = {
    "ctx": CTX, "alfa_base": ALFA_BASE, "f5_pesos": list(F5_PESOS),
    "f5_piso_score": F5_PISO_SCORE, "f3_lambda": F3_LAMBDA,
    "f3_limiar_exposicao": F3_LIMIAR_EXPOSICAO, "f1_beta": F1_BETA,
    "f7_temp": F7_TEMP, "f7_eps_exploracao": F7_EPS_EXPLORACAO,
    "f7_ema": F7_EMA, "f7_k0": F7_K0,
    "f7_prior_global": F7_PRIOR_GLOBAL,
}


def sha256_json(obj):
    """Hash canonico (JSON ordenado, sem espacos) de config/inventario."""
    bruto = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True).encode()
    return hashlib.sha256(bruto).hexdigest()


def hash_inventario(nomes, tamanhos, u_bruta):
    """Hash do inventario de modulos de treino na ordem fixa (nomes
    ordenados): nome, B_i em bytes e U_i bruto, por modulo."""
    if not (len(nomes) == len(tamanhos) == len(u_bruta)) or not nomes:
        raise ValueError("inventario vazio ou comprimentos divergentes")
    return sha256_json([{"nome": n, "bytes": int(b), "u": float(u)}
                        for n, b, u in zip(nomes, tamanhos, u_bruta)])


def _validar_tamanhos(tamanhos):
    if not tamanhos or any(not math.isfinite(b) or b <= 0
                           for b in tamanhos):
        raise ValueError("tamanhos B_i tem de ser finitos e > 0")


def _validar_n_s(n, s=None):
    if not n or any(isinstance(ni, bool) or not isinstance(ni, int)
                    or ni < 0 for ni in n):
        raise ValueError("n_i tem de ser inteiros >= 0")
    if s is not None and s != sum(n):
        raise ValueError(f"s={s} != sum(n_i)={sum(n)}")


def _validar_u(u, m):
    if len(u) != m or any(not math.isfinite(x) or not 0.0 <= x <= 1.0
                          for x in u):
        raise ValueError("U tem de ser finito, em [0,1], um por modulo")


def _normalizar_p(pesos):
    """P(i) = w_i / sum_j(w_j), explicito para todas as condicoes.

    Pesos invalidos (NaN, infinito, negativo, vazio, soma zero ou nao
    finita) levantam ValueError — nunca produzem probabilidades. Um
    peso individual 0 (ex.: underflow fora do horizonte congelado)
    da P(i)=0; dentro do horizonte (<=800 selecoes, B_i>200) todos
    os pesos das 5 condicoes sao > 0 em double (ver FREEZE.md C).
    Sem piso artificial aqui: os unicos pisos sao o score F5 (0.05,
    antes do peso) e a mistura F7 (0.1*P_alfa-0.5).
    """
    if not pesos:
        raise ValueError("pesos vazios")
    if any(not math.isfinite(w) or w < 0 for w in pesos):
        raise ValueError("peso invalido (NaN/infinito/negativo)")
    total = sum(pesos)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("soma dos pesos nao positiva/finita")
    p = [w / total for w in pesos]
    if any(not math.isfinite(x) for x in p) or abs(sum(p) - 1.0) > 1e-12:
        raise ValueError("probabilidades nao normalizadas/finitas")
    return p


class EstadoSelecao:
    """Contagens de selecao de UMA condicao (nunca herdado entre
    condicoes: instancia nova, zeros, em cada treinar()).

    n_i = sequencias ja selecionadas do modulo i (cada uma das 8
    selecoes de um passo conta 1, duplicados contam varias vezes);
    s = sum(n_i) = total de selecoes ja feitas. A selecao do passo t
    (0-indexado) le n/s dos passos < t (s = 8*t); registar() so e
    chamado depois do passo de otimizacao t.
    """

    def __init__(self, m):
        if isinstance(m, bool) or not isinstance(m, int) or m <= 0:
            raise ValueError("m tem de ser inteiro > 0")
        self.n = [0] * m
        self.passos_registados = 0

    @property
    def s(self):
        return sum(self.n)

    def registar(self, indices):
        if not indices:
            raise ValueError("indices vazios")
        for i in indices:
            if isinstance(i, bool) or not isinstance(i, int) \
                    or not 0 <= i < len(self.n):
                raise ValueError(f"indice de modulo invalido: {i!r}")
            self.n[i] += 1
        self.passos_registados += 1


def normalizar_minmax(valores):
    """[0,1] por min-max entre modulos; empate total -> 0.5 para todos.

    Empates parciais recebem exatamente o mesmo valor normalizado (sem
    desempate arbitrario); a ordem dos modulos e fixa (nomes ordenados).
    """
    if not valores or any(not math.isfinite(v) for v in valores):
        raise ValueError("min-max exige valores finitos nao vazios")
    lo, hi = min(valores), max(valores)
    if hi == lo:
        return [0.5] * len(valores)
    return [(v - lo) / (hi - lo) for v in valores]


def divida(n, s, m):
    """F1/F5: debt_i = 1 / (1 + n_i / (1 + s/M)). Sem historico: tudo 1."""
    _validar_n_s(n, s)
    if m != len(n):
        raise ValueError("m != numero de modulos")
    return [1.0 / (1.0 + ni / (1.0 + s / m)) for ni in n]


def exposicao(n, tamanhos, ctx=CTX):
    """r_i = n_i*ctx/B_i: bytes amostrados / tamanho do modulo."""
    _validar_tamanhos(tamanhos)
    _validar_n_s(n)
    if len(n) != len(tamanhos):
        raise ValueError("n e tamanhos com comprimentos divergentes")
    return [ni * ctx / b for ni, b in zip(n, tamanhos)]


def saturacao(n, tamanhos, ctx=CTX):
    """sat_i = 1 - exp(-r_i), com capacidade C_i = B_i/ctx sequencias."""
    return [1.0 - math.exp(-r) for r in exposicao(n, tamanhos, ctx)]


def probs_alfa(tamanhos, alfa=ALFA_BASE):
    """Controlo: p_i proporcional a B_i^alfa."""
    _validar_tamanhos(tamanhos)
    return _normalizar_p([b ** alfa for b in tamanhos])


def probs_f1(n, s, beta=F1_BETA):
    """F1 divida de cobertura (controlo): w_i = debt_i^beta, sem termo
    de tamanho. Sem historico -> uniforme."""
    return _normalizar_p([d ** beta for d in divida(n, s, len(n))])


def probs_f3(tamanhos, u_norm, n, ctx=CTX, lam=F3_LAMBDA):
    """F3 novidade estrutural com guarda de saturacao.

    w_i = B_i^-0.5 * exp(lam*(U_norm_i - 0.5)) * guarda_i
    guarda_i = 1                     se r_i < 1
             = exp(-(r_i - 1))      se r_i >= 1   (continua, nunca 0)
    U_norm e a novidade 4-gramas normalizada min-max (ver novidade_4gramas).
    """
    _validar_u(u_norm, len(tamanhos))
    r = exposicao(n, tamanhos, ctx)
    pesos = []
    for b, u, ri in zip(tamanhos, u_norm, r):
        guarda = 1.0 if ri < F3_LIMIAR_EXPOSICAO else math.exp(-(ri - F3_LIMIAR_EXPOSICAO))
        pesos.append(b ** ALFA_BASE * math.exp(lam * (u - 0.5)) * guarda)
    return _normalizar_p(pesos)


def componentes_f5(tamanhos, u_bruta, n, s, ctx=CTX):
    """Componentes F5 normalizados min-max ANTES dos pesos 0.5/0.5/0.5."""
    _validar_tamanhos(tamanhos)
    _validar_u(u_bruta, len(tamanhos))
    _validar_n_s(n, s)
    return {
        "divida_norm": normalizar_minmax(divida(n, s, len(n))),
        "novidade_norm": normalizar_minmax(u_bruta),
        "saturacao_norm": normalizar_minmax(saturacao(n, tamanhos, ctx)),
    }


def probs_f5(tamanhos, u_bruta, n, s, ctx=CTX):
    """F5 cobertura + novidade - saturacao, sobre base alfa -0.5.

    score_i = 0.5*divida_norm_i + 0.5*novidade_norm_i - 0.5*saturacao_norm_i
    w_i = B_i^-0.5 * max(score_i, 0.05);  p_i = w_i / sum(w)
    Sem historico: divida e saturacao empatam -> norm 0.5/0.5, logo
    score_i = 0.5*novidade_norm_i (clip 0.05).
    Devolve (probs, score) para registo/testes.
    """
    c = componentes_f5(tamanhos, u_bruta, n, s, ctx)
    w_div, w_nov, w_sat = F5_PESOS
    score = [w_div * d + w_nov * u - w_sat * sat
             for d, u, sat in zip(c["divida_norm"], c["novidade_norm"],
                                  c["saturacao_norm"])]
    pesos = [b ** ALFA_BASE * max(sc, F5_PISO_SCORE)
             for b, sc in zip(tamanhos, score)]
    return _normalizar_p(pesos), score


def _quatro_gramas_distintos(dados):
    """Conjunto de 4-gramas (ints de 32 bits) de um modulo de treino."""
    vistos = set()
    codigo = 0
    for k, byte in enumerate(dados):
        codigo = ((codigo << 8) | byte) & 0xFFFFFFFF
        if k >= 3:
            vistos.add(codigo)
    return vistos


def novidade_4gramas(modulos):
    """U_i so do corpus de TREINO: raridade estrutural media do modulo.

    U_i = media, sobre os 4-gramas distintos g do modulo i, de
          (1 - df(g)/M),  df(g) = nº de modulos de treino que contem g.
    Em [0,1]; alto = estruturas raras nos outros modulos. Modulo com
    menos de 4 bytes -> U_i = 0.5 (neutro). Duas passagens para nao
    guardar todos os conjuntos em memoria. Deterministico.
    `modulos`: lista de bytes/bytearray na ordem fixa dos nomes ordenados.
    Tokenizacao: bytes crus (0-255), sem BPE nem normalizacao; 4-gramas
    sao janelas consecutivas de 4 bytes com passo 1, DISTINTOS por
    modulo (duplicados internos contam uma vez; frequencia interna nao
    pesa). df(g) conta modulos que contem g pelo menos uma vez; gramas
    ausentes do modulo nao entram na media; grama unico (df=1) vale
    1-1/M, grama em todos (df=M) vale 0. Agregacao: media nao ponderada
    sobre os distintos. Os bytes de cada modulo sao a concatenacao dos
    ficheiros do grupo (ver FREEZE.md A): 4-gramas que cruzam fronteiras
    de ficheiro dentro da concatenacao contam como os outros.
    """
    if not modulos:
        raise ValueError("sem modulos")
    modulos = [bytes(d) if isinstance(d, (bytes, bytearray, memoryview))
               else (_ for _ in ()).throw(
                   ValueError("modulo nao e bytes")) for d in modulos]
    m = len(modulos)
    df = Counter()
    for dados in modulos:
        for g in _quatro_gramas_distintos(dados):
            df[g] += 1
    u = []
    for dados in modulos:
        distintos = _quatro_gramas_distintos(dados)
        if not distintos:
            u.append(0.5)
        else:
            u.append(sum(1.0 - df[g] / m for g in distintos) / len(distintos))
    return u


class EstimadorF7:
    """Beneficio marginal estimado so com treino ate ao passo anterior.

    Estado atualizado DEPOIS de cada passo com as losses por sequencia
    desse passo (nunca futuro, nunca validacao):
    - L_ema_i: EMA (0.3) da loss media por token das sequencias do
      modulo i ja treinadas; m_i = nº dessas sequencias.
    - L_global: EMA (0.3) da loss media de cada lote; prior ln(256).
    Previsao para o passo corrente:
    - Lhat_i = (m_i*L_ema_i + K0*L_global) / (m_i + K0), K0 = 4
      (sem historico: Lhat_i = L_global, igual para todos).
    - b_i = Lhat_i * exp(-r_i), r_i = n_i*ctx/B_i (decaimento por
      repeticao/saturacao).
    - tau = 0.5 * media_i(b_i)  (temperatura 0.5 exata);
      p_soft_i proporcional a exp(b_i/tau)  [estabilizado por max].
    - piso de exploracao: p = 0.9*p_soft + 0.1*p_alfa-0.5.
    Se media(b) == 0 (impossivel com losses finitas > 0, guarda apenas),
    p_soft cai para a base alfa -0.5.
    """

    def __init__(self, m):
        if isinstance(m, bool) or not isinstance(m, int) or m <= 0:
            raise ValueError("m tem de ser inteiro > 0")
        self.m = [0] * m
        self.l_ema = [None] * m
        self.l_global = F7_PRIOR_GLOBAL

    def beneficio(self, tamanhos, n, ctx=CTX):
        if len(tamanhos) != len(self.m):
            raise ValueError("tamanhos != numero de modulos do estimador")
        r = exposicao(n, tamanhos, ctx)
        b = []
        for i in range(len(tamanhos)):
            if self.m[i] == 0:
                lhat = self.l_global
            else:
                lhat = (self.m[i] * self.l_ema[i] + F7_K0 * self.l_global) \
                    / (self.m[i] + F7_K0)
            b.append(lhat * math.exp(-r[i]))
        return b

    def probs(self, tamanhos, n, ctx=CTX):
        b = self.beneficio(tamanhos, n, ctx)
        media = sum(b) / len(b)
        base = probs_alfa(tamanhos)
        if media <= 0:
            return base, b
        tau = F7_TEMP * media
        bmax = max(b)
        soft = _normalizar_p([math.exp((bi - bmax) / tau) for bi in b])
        p = [(1.0 - F7_EPS_EXPLORACAO) * ps + F7_EPS_EXPLORACAO * pb
             for ps, pb in zip(soft, base)]
        return _normalizar_p(p), b

    def atualizar(self, indices, losses_por_sequencia):
        """Chamar so depois do passo de otimizacao, com as losses por
        sequencia desse passo (forward anterior a atualizacao dos pesos).
        Cada sequencia atribui a sua loss media por token, inteira, ao
        modulo de onde foi amostrada; duplicados no mesmo passo sao
        observacoes separadas, processadas sequencialmente na ordem do
        lote (a ordem afeta a EMA individual, nunca a selecao desse
        passo, que ja aconteceu). L_global atualiza UMA vez por passo,
        com a media do lote — nao sequencialmente por sequencia."""
        if not indices or len(indices) != len(losses_por_sequencia):
            raise ValueError("indices/losses vazios ou divergentes")
        for i, loss in zip(indices, losses_por_sequencia):
            if isinstance(i, bool) or not isinstance(i, int) \
                    or not 0 <= i < len(self.m):
                raise ValueError(f"indice de modulo invalido: {i!r}")
            if not math.isfinite(loss) or loss < 0:
                raise ValueError("loss por sequencia invalida")
            self.l_ema[i] = loss if self.l_ema[i] is None else \
                (1.0 - F7_EMA) * self.l_ema[i] + F7_EMA * loss
            self.m[i] += 1
        media_lote = sum(losses_por_sequencia) / len(losses_por_sequencia)
        self.l_global = (1.0 - F7_EMA) * self.l_global + F7_EMA * media_lote
