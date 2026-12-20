"""Confirmacao F1-Coverage v1 T=600 (preparado 2026-12-20, NAO lancado).

Base congelada: screening F em ../f-screening-2026-12-20/ (FREEZE.md).
F1 EXATA do screening, sem alterar parametros: divida de cobertura
debt_i = 1/(1 + n_i/(1 + s/M)), w_i = debt_i^1 (expoente 1), SEM termo
de tamanho, SEM piso/clipping (debt em (0,1]; minimo no horizonte
n_i=s=4800 -> debt ~0,0071 > 0), n_i = sequencias ja selecionadas do
modulo i antes do passo corrente, s = sum(n_i) = 8*t, atualizacao
(registar) so DEPOIS do passo de otimizacao. Implementacao de treino
importa f_politicas do repo (lab/f_politicas.py) e ABORTA se o hash
SHA-256 desse ficheiro diferir do hash congelado do screening.

4 condicoes x T=600, seeds novas desde 200 (iniciais 200-223, extensao
224+): F1, FIXO-0.5, FIXO-0.75, FIXO-EFF (fixo alfa_eff(F1)).
alfa_eff(F1): exposicao media da F1 por SIMULACAO DO SELETOR de 600
passos sobre o inventario real (preflight unico, sem treinar):
512 replicas Monte Carlo do seletor (batch 8/passo, seed de simulacao
congelada, numpy PCG64), p_bar = media das probabilidades F1 por passo
sobre replicas e passos (peso igual/passo); alfa_eff =
argmin_a JS(p_bar || p_a), JS em nats, grelha -2,000..2,000 passo
0,001, empate fica o menor a, p_a proporcional a B_i^a (tamanhos reais
de treino). Nota: por simetria (F1 ignora tamanho) E[p_i]=1/M exato,
logo alfa_eff esperado ~0 (controlo ~uniforme, mesma exposicao media;
o que se isola e o feedback negativo de cobertura vs iid uniforme) —
a simulacao estima-o e o valor sai selado no manifesto, nao assumido.
Manifesto do preflight selado por hash_manifesto_sha256 (inventario
nomes+tamanhos, hash corpus, hash f_politicas, config, simulacao,
alfa_eff, p_bar). Treinar sem manifesto, ou com qualquer mismatch de
selo/inventario/hash/alfa_eff recalculado, ABORTA antes de treinar.

Config identica ao screening: modelo 21.441.792 params (d384, 12
camadas, 6 cabecas, ctx128, batch8), FP32 sem autocast, AdamW lr 1e-3
constante sem scheduler/warmup, betas 0,9/0,95, wd 0,1 matrizes/0
resto, clip 1,0. Mesma inicializacao e common random numbers por seed
(gerador seed+100000; cada passo consome 1 multinomial + 8 randint
qualquer que seja a condicao); ordem rodada equilibrada ((seed-200)%4;
nas 24 seeds iniciais cada condicao ocupa cada posicao 6 vezes).
Aquecimento 2 passos adicionais uma vez por job (descartavel, nao
conta no orcamento). Overhead do calculo de probabilidades cronometrado
por condicao e incluido no tempo. Erro numa condicao registado no
JSON, nao apaga as outras. Primaria: loss de validacao fixa final
(base.avaliar, janelas fixas seed 1234), nunca lida pelo controlador.

N: 24 seeds iniciais; reavaliacao CEGA de variancia (analise cega so
s/N, sem medias) s_max = max SD amostral das diferencas emparelhadas
d = L_F1 - L_controlo contra os 3 controlos;
N = max(24, ceil((3,236*s_max/0,01)^2)), automatico ate 96; N>96
exige decisao do hugi. Promocao (analise final): nas 3 comparacoes,
diferenca media <= -0,01, vitorias >= ceil(2N/3), IC ajustado Holm3
exclui zero favoravel. Ver FREEZE.md (incl. nota de validade da
reestimacao adaptativa).
Imports de torch/exp0003/f_politicas preguicosos: funcoes puras +
numpy testaveis sem torch. No repo espera exp0003.py e f_politicas.py
em lab/ (hash do segundo verificado contra o freeze do screening).
"""
import argparse, copy, hashlib, json, math, os, time
from pathlib import Path

import numpy as np

PARAMS = 21_441_792
PASSOS = 600
BATCH = 8
CTX = 128
CFG = dict(d=384, camadas=12, cabecas=6, ctx=CTX, batch=BATCH, passos=PASSOS)
SEED_INICIAL = 200
N_INICIAL = 24
N_TETO_AUTOMATICO = 96
DELTA = 0.01
Z_SOMA = 3.236  # z Holm3 bilateral (2,394) + z potencia 80% (0,842)
F1_BETA = 1.0   # expoente original do screening; nao alterar
HASH_F_POLITICAS_ESPERADO = (
    "c9973c4401a0fc5c1322ed157defdeee6f2130f7537e3b5d620bffcccd4c797c")
# Simulacao do seletor p/ alfa_eff (congelada)
SIM_REPLICAS = 512
SIM_SEED = 20261220
GRELHA_MIN, GRELHA_MAX, GRELHA_PASSO = -2.0, 2.0, 0.001
CONTROLOS = ["FIXO-0.5", "FIXO-0.75", "FIXO-EFF"]


# ---------------------------------------------------------------- puras
def montar_condicoes(alfa_eff):
    return [
        {"nome": "F1", "tipo": "f1_divida_cobertura", "alfa_fixo": None},
        {"nome": "FIXO-0.5", "tipo": "fixo", "alfa_fixo": -0.5},
        {"nome": "FIXO-0.75", "tipo": "fixo", "alfa_fixo": -0.75},
        {"nome": "FIXO-EFF", "tipo": "fixo_alfa_eff", "alfa_fixo": alfa_eff},
    ]


def ordem_da_seed(seed, condicoes):
    """Rotacao equilibrada: (seed-200) % 4; em 200-223 cada condicao
    ocupa cada posicao exatamente 6 vezes (posicao media 1,5)."""
    rot = (seed - SEED_INICIAL) % len(condicoes)
    return list(condicoes[rot:]) + list(condicoes[:rot])


def n_formula(s_max):
    """N total pela reavaliacao cega: max(24, ceil((3,236*s/0,01)^2))."""
    if not math.isfinite(s_max) or s_max < 0:
        raise ValueError("s_max invalido")
    return max(N_INICIAL, math.ceil((Z_SOMA * s_max / DELTA) ** 2))


def decisao_extensao(s_max):
    n = n_formula(s_max)
    return {"s_max": s_max, "n_total": n,
            "n_extensao": max(0, n - N_INICIAL),
            "automatico": n <= N_TETO_AUTOMATICO,
            "requer_hugi": n > N_TETO_AUTOMATICO}


def probs_f1_numpy(n, s):
    """F1 vetorizada p/ simulacao: debt^1 normalizada, sem tamanho,
    sem piso/clipping. n: array (..., M) de contagens; s escalar ou
    array compativel. Identica a f_politicas.probs_f1 (testado)."""
    n = np.asarray(n, dtype=np.float64)
    m = n.shape[-1]
    debt = 1.0 / (1.0 + n / (1.0 + np.asarray(s, dtype=np.float64) / m))
    w = debt ** F1_BETA
    return w / w.sum(axis=-1, keepdims=True)


def _js(p, q):
    """Jensen-Shannon em nats (max ln2)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)

    def kl(a, b):
        pos = a > 0
        return float(np.sum(a[pos] * np.log(a[pos] / b[pos])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def alfa_eff_js(p_bar, tamanhos):
    """argmin_a JS(p_bar||p_a), p_a prop. B_i^a, grelha congelada
    -2,000..2,000 passo 0,001; empate (estrito) fica o menor a."""
    tamanhos = np.asarray(tamanhos, dtype=np.float64)
    if tamanhos.ndim != 1 or len(tamanhos) == 0 \
            or np.any(~np.isfinite(tamanhos)) or np.any(tamanhos <= 0):
        raise ValueError("tamanhos invalidos")
    log_b = np.log(tamanhos)
    log_b = log_b - log_b.mean()  # estabilidade; nao muda p_a
    melhor_a, melhor_js = None, None
    n_passos = int(round((GRELHA_MAX - GRELHA_MIN) / GRELHA_PASSO))
    for k in range(n_passos + 1):
        a = round(GRELHA_MIN + k * GRELHA_PASSO, 3)
        w = np.exp(a * log_b)
        v = _js(p_bar, w / w.sum())
        if melhor_js is None or v < melhor_js:
            melhor_a, melhor_js = a, v
    return melhor_a, melhor_js


def simular_seletor_f1(tamanhos, replicas=SIM_REPLICAS, passos=PASSOS,
                       batch=BATCH, seed_sim=SIM_SEED):
    """Simulacao Monte Carlo do seletor F1 (sem treinar): replicas
    independentes de 600 passos x batch 8 sobre M modulos. Em cada
    passo t (0-indexado, s=8t) as probabilidades leem contagens dos
    passos < t; amostragem por CDF inversa com uniformes do gerador
    congelado (numpy PCG64, seed_sim); contagens atualizam depois.
    p_bar = media de p_t sobre replicas e passos (exposicao media,
    peso igual/passo). Devolve p_bar, frequencia realizada media,
    alfa_eff e JS residual. Deterministica dado (M, tamanhos, seed)."""
    tamanhos = list(tamanhos)
    m = len(tamanhos)
    if m == 0 or any(not math.isfinite(b) or b <= 0 for b in tamanhos):
        raise ValueError("tamanhos invalidos")
    rng = np.random.default_rng(seed_sim)
    n = np.zeros((replicas, m), dtype=np.float64)
    p_bar = np.zeros(m, dtype=np.float64)
    linhas = np.repeat(np.arange(replicas), batch)
    for t in range(passos):
        p = probs_f1_numpy(n, batch * t)
        p_bar += p.mean(axis=0) / passos
        cdf = np.cumsum(p, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((replicas, batch))
        # primeiro indice com cdf > u (CDF inversa)
        idx = np.minimum((u[:, :, None] >= cdf[:, None, :]).sum(axis=2),
                         m - 1)
        np.add.at(n, (linhas, idx.ravel()), 1.0)
    frequencia = n.sum(axis=0) / (replicas * batch * passos)
    ae, js_res = alfa_eff_js(p_bar, tamanhos)
    return {"p_bar": p_bar.tolist(), "frequencia_media": frequencia.tolist(),
            "alfa_eff": ae, "js_residual": js_res,
            "js_frequencia": _js(frequencia, _dist_alfa(tamanhos, ae)),
            "replicas": replicas, "passos": passos, "batch": batch,
            "seed_simulacao": seed_sim, "modulos": m}


def _dist_alfa(tamanhos, alfa):
    w = np.asarray(tamanhos, dtype=np.float64) ** alfa
    return w / w.sum()


# ---------------------------------------------------------------- manifesto
def _canonico(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _sha256_texto(texto):
    return hashlib.sha256(texto.encode()).hexdigest()


def hash_inventario(nomes, tamanhos):
    return _sha256_texto(_canonico([[n, int(b)] for n, b
                                     in zip(nomes, tamanhos)]))


def selar(manifesto):
    corpo = {k: v for k, v in manifesto.items()
             if k != "hash_manifesto_sha256"}
    manifesto["hash_manifesto_sha256"] = _sha256_texto(_canonico(corpo))
    return manifesto


def construir_manifesto(nomes, tamanhos, corpus_hash, hash_f_politicas):
    if hash_f_politicas != HASH_F_POLITICAS_ESPERADO:
        raise ValueError(
            "f_politicas.py difere do hash congelado do screening F: "
            f"{hash_f_politicas} != {HASH_F_POLITICAS_ESPERADO}")
    sim = simular_seletor_f1(tamanhos)
    p_bar_r = [round(x, 12) for x in sim["p_bar"]]
    return selar({
        "experimento": "F1-CONFIRMACAO-600",
        "versao": "F1-Coverage v1",
        "config": {"passos": PASSOS, "batch": BATCH, "ctx": CTX, "d": 384,
                   "camadas": 12, "cabecas": 6, "lr": 1e-3,
                   "f1": "debt_i=1/(1+n_i/(1+s/M)); w_i=debt_i^1; "
                         "sem tamanho; sem piso/clipping; "
                         "atualizacao depois do passo"},
        "corpus_hash_global": corpus_hash,
        "hash_f_politicas_py": hash_f_politicas,
        "inventario": {"nomes": list(nomes),
                       "tamanhos_bytes": [int(b) for b in tamanhos],
                       "modulos_treino": len(nomes),
                       "hash_inventario": hash_inventario(nomes, tamanhos)},
        "simulacao_seletor": {
            "replicas": sim["replicas"], "passos": sim["passos"],
            "batch": sim["batch"], "seed_simulacao": sim["seed_simulacao"],
            "gerador": "numpy PCG64 default_rng",
            "numpy_versao": np.__version__,
            "p_bar": p_bar_r,
            "hash_p_bar": _sha256_texto(_canonico(p_bar_r)),
            "frequencia_media": [round(x, 12)
                                  for x in sim["frequencia_media"]]},
        "alfa_eff": {"alfa_eff": sim["alfa_eff"],
                     "js_residual": sim["js_residual"],
                     "js_frequencia_media": sim["js_frequencia"],
                     "grelha": [GRELHA_MIN, GRELHA_MAX, GRELHA_PASSO]},
        "n_inicial": N_INICIAL, "n_teto_automatico": N_TETO_AUTOMATICO,
        "seed_inicial": SEED_INICIAL, "delta": DELTA, "z_soma": Z_SOMA,
    })


def verificar_manifesto(manifesto, nomes, tamanhos, corpus_hash,
                        hash_f_politicas):
    """Levanta ValueError em qualquer mismatch; devolve alfa_eff.
    Recalcula a simulacao do seletor e exige alfa_eff identico."""
    corpo = {k: v for k, v in manifesto.items()
             if k != "hash_manifesto_sha256"}
    if manifesto.get("hash_manifesto_sha256") != _sha256_texto(
            _canonico(corpo)):
        raise ValueError("selo do manifesto invalido")
    if hash_f_politicas != HASH_F_POLITICAS_ESPERADO:
        raise ValueError("f_politicas.py local difere do hash congelado "
                         "do screening F")
    if manifesto["hash_f_politicas_py"] != hash_f_politicas:
        raise ValueError("hash f_politicas do manifesto difere do local")
    inv = manifesto["inventario"]
    if inv["nomes"] != list(nomes) \
            or inv["tamanhos_bytes"] != [int(b) for b in tamanhos] \
            or inv["hash_inventario"] != hash_inventario(nomes, tamanhos):
        raise ValueError("inventario local difere do manifesto")
    if manifesto["corpus_hash_global"] != corpus_hash:
        raise ValueError("hash do corpus difere do manifesto")
    if manifesto["config"]["passos"] != PASSOS:
        raise ValueError("passos do manifesto diferem do freeze")
    sim = simular_seletor_f1(tamanhos)
    reg = manifesto["alfa_eff"]
    if sim["alfa_eff"] != reg["alfa_eff"] \
            or abs(sim["js_residual"] - reg["js_residual"]) > 1e-12:
        raise ValueError("alfa_eff recalculado difere do manifesto: "
                         f"{sim['alfa_eff']} != {reg['alfa_eff']}")
    p_bar_r = [round(x, 12) for x in sim["p_bar"]]
    if _sha256_texto(_canonico(p_bar_r)) != \
            manifesto["simulacao_seletor"]["hash_p_bar"]:
        raise ValueError("p_bar recalculado difere do manifesto")
    return sim["alfa_eff"]


# ---------------------------------------------------------------- treino
def lote_com_probs(modulos_treino, nomes, probs, batch, ctx, ger, torch):
    """Amostra batch sequencias segundo probs (ordem = nomes). Consome
    o gerador sempre da mesma forma (1 multinomial + batch randint),
    qualquer que seja a condicao — CRN entre condicoes (screening)."""
    p = torch.tensor(probs, dtype=torch.double)
    esc = torch.multinomial(p, batch, replacement=True, generator=ger)
    xs, ys, indices = [], [], []
    for i in esc.tolist():
        indices.append(i)
        d = modulos_treino[nomes[i]]
        j = int(torch.randint(len(d) - ctx - 1, (1,), generator=ger))
        xs.append(d[j:j + ctx])
        ys.append(d[j + 1:j + ctx + 1])
    return torch.stack(xs), torch.stack(ys), indices


def probabilidades(cond, tamanhos, n, s, pol):
    """Probs do passo usando so contagens de passos anteriores."""
    if cond["nome"] == "F1":
        return pol.probs_f1(n, s)  # beta=1, sem tamanho, sem piso
    return pol.probs_alfa(tamanhos, cond["alfa_fixo"])


def treinar(cond, seed, val, modulos, nomes, tamanhos, estado,
            torch, F, base, pol):
    modelo = base.Transformer(CFG["d"], CFG["camadas"], CFG["cabecas"],
                              CFG["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2],
          "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2],
          "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    selecao = pol.EstadoSelecao(len(nomes))
    n = selecao.n  # referencia viva; so muda em selecao.registar()
    overhead = 0.0
    loss_inicial = loss_final = None
    t0 = time.perf_counter()
    for passo in range(CFG["passos"]):
        s = selecao.s
        assert s == passo * CFG["batch"]
        te = time.perf_counter()
        probs = probabilidades(cond, tamanhos, n, s, pol)
        overhead += time.perf_counter() - te
        x, y, indices = lote_com_probs(modulos["treino"], nomes, probs,
                                       CFG["batch"], CFG["ctx"], ger,
                                       torch)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item())
        if passo == 0:
            loss_inicial = loss.item()
        loss_final = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        selecao.registar(indices)  # atualizacao so depois do passo
    tempo_treino = time.perf_counter() - t0
    v = base.avaliar(modelo, val, CFG["batch"], CFG["ctx"])
    total_seq = selecao.s
    assert total_seq == CFG["passos"] * CFG["batch"] == 4800
    realizadas = sorted((ni / total_seq for ni in n if ni > 0),
                        reverse=True)
    entropia = -sum(p * math.log(p) for p in realizadas)
    r = pol.exposicao(n, tamanhos, CFG["ctx"])
    debt_final = pol.divida(n, total_seq, len(nomes))
    return {
        "condicao": cond["nome"], "tipo": cond["tipo"],
        "alfa_fixo": cond["alfa_fixo"], "seed": seed,
        "loss_validacao_final": round(v, 6),
        "loss_treino_inicial": round(loss_inicial, 6),
        "loss_treino_final": round(loss_final, 6),
        "tempo_treino_s": round(tempo_treino, 3),
        "overhead_seletor_s": round(overhead, 4),
        "overhead_seletor_pct": round(100 * overhead / tempo_treino, 3),
        "throughput_seq_s": round(total_seq / tempo_treino, 2),
        "throughput_tokens_s": round(total_seq * CFG["ctx"]
                                     / tempo_treino, 1),
        "modulos_distintos_amostrados": sum(1 for ni in n if ni > 0),
        "modulos_nunca_amostrados": sum(1 for ni in n if ni == 0),
        "contagem_min": min(n), "contagem_max": max(n),
        "modulos_treino": len(nomes),
        "entropia_realizada_nats": round(entropia, 4),
        "top10_realizado": round(sum(realizadas[:10]), 4),
        "modulos_r_ge_1": sum(1 for ri in r if ri >= 1.0),
        "debt_final_min": round(min(debt_final), 6),
        "debt_final_max": round(max(debt_final), 6),
    }


def aquecer(modulos, nomes, tamanhos, estado, torch, F, base, pol):
    """2 passos descartaveis adicionais, uma vez por job (screening)."""
    modelo = base.Transformer(CFG["d"], CFG["camadas"], CFG["cabecas"],
                              CFG["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3,
                            betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(999)
    probs = pol.probs_alfa(tamanhos)
    t0 = time.perf_counter()
    for _ in range(2):
        x, y, _ = lote_com_probs(modulos["treino"], nomes, probs,
                                 CFG["batch"], CFG["ctx"], ger, torch)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return time.perf_counter() - t0


def _hash_ficheiro(nome):
    caminho = Path(__file__).with_name(nome)
    return (hashlib.sha256(caminho.read_bytes()).hexdigest()
            if caminho.exists() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true",
                    help="gera manifesto unico sem treinar e sai")
    ap.add_argument("--manifesto", default=None,
                    help="manifesto do preflight (obrigatorio p/ treinar)")
    args = ap.parse_args()
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    import f_politicas as pol
    hash_pol = _hash_ficheiro("f_politicas.py")
    _, val, corpus, modulos = base.carregar_corpus()
    nomes = sorted(modulos["treino"])
    tamanhos = [len(modulos["treino"][m]) for m in nomes]
    if args.preflight:
        man = construir_manifesto(nomes, tamanhos, corpus["hash_global"],
                                  hash_pol)
        Path("f1-confirmacao-manifesto.json").write_text(
            json.dumps(man, indent=2, ensure_ascii=False))
        print(f"PREFLIGHT modulos={len(nomes)} "
              f"alfa_eff={man['alfa_eff']['alfa_eff']} "
              f"js={man['alfa_eff']['js_residual']:.6f} "
              f"hash={man['hash_manifesto_sha256']}", flush=True)
        return
    if not args.manifesto:
        raise SystemExit("ABORTA: treinar sem manifesto do preflight")
    manifesto = json.loads(Path(args.manifesto).read_text())
    alfa_eff = verificar_manifesto(manifesto, nomes, tamanhos,
                                   corpus["hash_global"], hash_pol)
    seed = int(os.environ.get("SEED", str(SEED_INICIAL)))
    assert seed >= SEED_INICIAL, "seed fora da matriz (desde 200)"
    torch.manual_seed(seed)
    m0 = base.Transformer(CFG["d"], CFG["camadas"], CFG["cabecas"],
                          CFG["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    try:
        tempo_aquecimento = aquecer(modulos, nomes, tamanhos, estado,
                                    torch, F, base, pol)
        erro_aquecimento = None
    except Exception as e:  # nao apaga as condicoes; cada uma regista
        tempo_aquecimento, erro_aquecimento = None, \
            f"{type(e).__name__}: {e}"
    condicoes = montar_condicoes(alfa_eff)
    ordem = ordem_da_seed(seed, condicoes)
    res = []
    for cond in ordem:
        try:
            res.append(treinar(cond, seed, val, modulos, nomes, tamanhos,
                               estado, torch, F, base, pol))
        except Exception as e:  # erro nao apaga as outras condicoes
            res.append({"condicao": cond["nome"], "tipo": cond["tipo"],
                        "alfa_fixo": cond["alfa_fixo"], "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
    res.sort(key=lambda r: [c["nome"] for c in condicoes].index(
        r["condicao"]))
    Path("f1-confirmacao.json").write_text(json.dumps({
        "experimento": "F1-CONFIRMACAO-600",
        "versao": "F1-Coverage v1",
        "cientifico": False, "seed": seed,
        "ordem_execucao": [c["nome"] for c in ordem],
        "config": CFG, "alfa_eff": alfa_eff,
        "hash_manifesto_sha256": manifesto["hash_manifesto_sha256"],
        "hash_inventario": hash_inventario(nomes, tamanhos),
        "hash_f_politicas_py": hash_pol,
        "hash_f1_confirmacao_py": _hash_ficheiro("f1_confirmacao.py"),
        "hash_exp0003_py": _hash_ficheiro("exp0003.py"),
        "corpus_hash_global": corpus.get("hash_global"),
        "numpy_versao": np.__version__, "torch_versao": torch.__version__,
        "orcamento_por_condicao": {
            "passos_otimizacao": PASSOS, "batch": BATCH, "ctx": CTX,
            "sequencias": PASSOS * BATCH,
            "tokens_alvo": PASSOS * BATCH * CTX},
        "aquecimento": {"passos": 2, "adicionais_aos_600": True,
                        "uma_vez_por_job": True, "seed_gerador": 999,
                        "tempo_s": tempo_aquecimento,
                        "erro": erro_aquecimento},
        "rng": {"inicializacao_seed": seed,
                "selecao_seed": seed + 100000,
                "avaliacao_seed": 1234},
        "resultados": res,
    }, indent=2, ensure_ascii=False))
    for r in res:
        if "erro" in r:
            print(f"COND {r['condicao']} seed={seed} ERRO {r['erro']}",
                  flush=True)
        else:
            print(f"COND {r['condicao']} seed={seed} "
                  f"loss={r['loss_validacao_final']} "
                  f"tempo={r['tempo_treino_s']} "
                  f"overhead={r['overhead_seletor_s']}", flush=True)


if __name__ == "__main__":
    main()
