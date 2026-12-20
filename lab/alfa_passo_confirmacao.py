"""Confirmacao Alfa-Passo T=600 (preparado 2026-12-20, NAO lancado).

Finalistas do screening run 50571541742 (seeds 88-95, 100 passos):
AP4-linear-subida media 2,9468, dif. emparelhada vs FIXO+0,10
-0,0368, 6/8 vitorias, sigma_d=0,0810; AP6-degrau-subida media
2,9670, dif. -0,0167, 5/8, sigma_d=0,0597.
6 condicoes x T=600, tau proporcional u=(s-1)/599, extremos
-0,75 -> +0,10; AP6 transita no passo 301 (passos 1-300 em -0,75,
301-600 em +0,10). Controlos: fixo -0,325 (media aritmetica dos
dois finalistas), fixo +0,10 (utilidade), fixo alfa_eff(AP4) e fixo
alfa_eff(AP6) (primarios; exposicao media equivalente via JS,
definicao congelada no screening).
alfa_eff real NAO e conhecido localmente (inventario real de 144
modulos nao acessivel sem corpus): sai do job preflight unico
(--preflight, sem treinar), selado por hash no manifesto. Treinar
sem manifesto, ou com qualquer mismatch de selo/inventario/hash do
corpus/alfa_eff recalculado, ABORTA antes de treinar. Estimativa
sintetica calibrada (declarada, nao usada): AP4 -0,322, AP6 -0,316.
N: minimo 24 seeds novas emparelhadas desde 132; formula K=2,
alfa 0,05 bilateral com Holm (alfa por teste 0,025, z=2,2414),
potencia 80% (z=0,8416), delta 0,01, maior sigma_d observado
pertinente (AP4 vs +0,10 = 0,0810): N=624. Ver FREEZE.md: este N
literal e o custo associado vao ao ChatGPT antes de qualquer
lancamento; sigma_d vs alfa_eff (exposicao semelhante) e
desconhecido e o proxy vs +0,10 provavelmente sobrestima.
Config identica ao screening: modelo 21,4M, batch 8, ctx 128, FP32,
AdamW lr 1e-3 constante, betas 0,9/0,95, wd 0,1/0, clip 1,0, mesma
inicializacao e CRN por seed, ordem equilibrada em pares de seeds
(par baralha, impar inverte; posicao media 2,5 exata).
Imports de torch/exp0003 preguicosos: funcoes puras testaveis sem
torch. No repo espera exp0003.py em lab/.
"""
import argparse, bisect, copy, hashlib, json, math, os, random, statistics, time
from collections import Counter
from pathlib import Path

PARAMS = 21_441_792
PASSOS = 600
SEED_INICIAL = 132
N_MINIMO = 24
DELTA = 0.01
Z_HOLM_K2 = 2.2414   # z bilateral alfa=0,05/2 por teste (Holm K=2)
Z_POTENCIA80 = 0.8416

# Screening seeds 88-95 (run 50571541742), valores por seed do relatorio
SCREENING = {
    "AP4-linear-subida": [2.9237, 2.9705, 2.8534, 3.0314,
                          2.8584, 2.9283, 3.0099, 2.9988],
    "AP6-degrau-subida": [3.0081, 3.0317, 2.9487, 2.9401,
                          2.9284, 3.0244, 2.9120, 2.9423],
    "FIXO+0.10": [2.9495, 3.0108, 3.0080, 2.9818,
                  3.0121, 2.9508, 2.9477, 3.0082],
}


def sigma_d_screening(nome):
    difs = [a - b for a, b in zip(SCREENING[nome], SCREENING["FIXO+0.10"])]
    return statistics.stdev(difs)  # amostral, n-1


def n_formula(sigma_d, delta=DELTA):
    """N total: K=2 Holm bilateral alfa0,05, potencia80, teto, min 24."""
    n = math.ceil(((Z_HOLM_K2 + Z_POTENCIA80) * sigma_d / delta) ** 2)
    return max(N_MINIMO, n)


SIGMA_D_AP4 = sigma_d_screening("AP4-linear-subida")   # 0,0810
SIGMA_D_AP6 = sigma_d_screening("AP6-degrau-subida")   # 0,0597
SIGMA_D_MAIOR = max(SIGMA_D_AP4, SIGMA_D_AP6)
N_FORMULA = n_formula(SIGMA_D_MAIOR)                   # 624 literal
SEEDS = list(range(SEED_INICIAL, SEED_INICIAL + N_FORMULA))


# ---------------------------------------------------------------- puras
def trajetoria(nome, T=PASSOS):
    """Alfa por passo t=0..T-1 (s=t+1, u=t/(T-1)), tau proporcional."""
    if nome == "AP4-linear-subida":
        return [-0.75 + 0.85 * (t / (T - 1)) for t in range(T)]
    if nome == "AP6-degrau-subida":
        # u<0,5 -> -0,75; T=600: passos 1-300 em -0,75, 301-600 em +0,10
        return [-0.75 if t / (T - 1) < 0.5 else 0.10 for t in range(T)]
    raise ValueError(f"dinamica desconhecida: {nome}")


def montar_condicoes(alfa_eff_ap4, alfa_eff_ap6):
    return [
        {"nome": "AP4-linear-subida", "tipo": "dinamica", "alfa_fixo": None},
        {"nome": "AP6-degrau-subida", "tipo": "dinamica", "alfa_fixo": None},
        {"nome": "FIXO-0.325", "tipo": "fixo_media", "alfa_fixo": -0.325},
        {"nome": "FIXO+0.10", "tipo": "fixo_utilidade", "alfa_fixo": 0.10},
        {"nome": "FIXO-EFF-AP4", "tipo": "fixo_alfa_eff",
         "alfa_fixo": alfa_eff_ap4},
        {"nome": "FIXO-EFF-AP6", "tipo": "fixo_alfa_eff",
         "alfa_fixo": alfa_eff_ap6},
    ]


def trajetoria_condicao(cond, T=PASSOS):
    if cond["alfa_fixo"] is not None:
        return [cond["alfa_fixo"]] * T
    return trajetoria(cond["nome"], T)


def ordem_da_seed(seed, condicoes):
    """Pares de seeds: par baralha (stream seed_par+300000), impar
    inverte; posicao media de cada condicao = 2,5 exato (0..5)."""
    seed_par = seed if seed % 2 == 0 else seed - 1
    ordem = list(condicoes)
    random.Random(seed_par + 300000).shuffle(ordem)
    if seed % 2 == 1:
        ordem.reverse()
    return ordem


def uniformes_da_seed(seed, T, batch):
    g_mod = random.Random(seed + 100000)
    g_pos = random.Random(seed + 200000)
    return ([[g_mod.random() for _ in range(batch)] for _ in range(T)],
            [[g_pos.random() for _ in range(batch)] for _ in range(T)])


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
    """Definicao congelada (screening FREEZE seccao 5): p_bar exposicao
    media temporal peso igual/passo; alfa_eff=argmin_a JS(p_bar||p_a),
    JS nats, grelha -1,000..1,000 passo 0,001, empate fica menor a."""
    p_bar = [0.0] * len(tamanhos)
    for alfa in traj:
        p = _distribuicao(tamanhos, alfa)
        for i, x in enumerate(p):
            p_bar[i] += x / len(traj)
    js_res, ae = min((_js(p_bar, _distribuicao(tamanhos, a / 1000)), a / 1000)
                     for a in range(-1000, 1001))
    return ae, js_res


def escolher_por_uniforme(probabilidades, u):
    acum, cdf = 0.0, []
    for p in probabilidades:
        acum += p
        cdf.append(acum)
    return min(bisect.bisect_left(cdf, u), len(probabilidades) - 1)


# ---------------------------------------------------------------- manifesto
def _canonico(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def selar(manifesto):
    corpo = {k: v for k, v in manifesto.items()
             if k != "hash_manifesto_sha256"}
    manifesto["hash_manifesto_sha256"] = hashlib.sha256(
        _canonico(corpo).encode()).hexdigest()
    return manifesto


def verificar_manifesto(manifesto, nomes, tamanhos, corpus_hash):
    """Levanta ValueError em qualquer mismatch; devolve alfa_effs."""
    corpo = {k: v for k, v in manifesto.items()
             if k != "hash_manifesto_sha256"}
    esperado = hashlib.sha256(_canonico(corpo).encode()).hexdigest()
    if manifesto.get("hash_manifesto_sha256") != esperado:
        raise ValueError("selo do manifesto invalido")
    inv = manifesto["inventario"]
    if inv["nomes"] != list(nomes) or inv["tamanhos_bytes"] != list(tamanhos):
        raise ValueError("inventario local difere do manifesto")
    if manifesto["corpus_hash_global"] != corpus_hash:
        raise ValueError("hash do corpus difere do manifesto")
    if manifesto["config"]["passos"] != PASSOS:
        raise ValueError("passos do manifesto diferem do freeze")
    effs = {}
    for nome in ("AP4-linear-subida", "AP6-degrau-subida"):
        ae, js_res = alfa_eff_js(list(tamanhos), trajetoria(nome))
        reg = manifesto["alfa_eff"][nome]
        if ae != reg["alfa_eff"] or abs(js_res - reg["js_residual"]) > 1e-9:
            raise ValueError(f"alfa_eff recalculado difere do manifesto: {nome}")
        effs[nome] = ae
    return effs


def construir_manifesto(nomes, tamanhos, corpus_hash):
    effs = {}
    for nome in ("AP4-linear-subida", "AP6-degrau-subida"):
        ae, js_res = alfa_eff_js(list(tamanhos), trajetoria(nome))
        effs[nome] = {"alfa_eff": ae, "js_residual": js_res}
    return selar({
        "experimento": "ALFA-PASSO-CONFIRMACAO-600",
        "config": {"passos": PASSOS, "batch": 8, "ctx": 128, "d": 384,
                   "camadas": 12, "cabecas": 6, "lr": 1e-3,
                   "tau": "proporcional u=(s-1)/599, extremos -0,75->+0,10",
                   "ap6_transicao_passo": 301},
        "corpus_hash_global": corpus_hash,
        "inventario": {"nomes": list(nomes),
                       "tamanhos_bytes": list(tamanhos),
                       "modulos_treino": len(nomes)},
        "alfa_eff": effs,
        "sigma_d_screening": {"AP4_vs_+0.10": SIGMA_D_AP4,
                              "AP6_vs_+0.10": SIGMA_D_AP6},
        "n_formula_literal": N_FORMULA, "n_minimo": N_MINIMO,
        "seed_inicial": SEED_INICIAL,
    })


# ---------------------------------------------------------------- treino
def lote_passo(modulos, nomes, tamanhos, ctx, alfa, u_mod, u_pos,
               contagens, torch):
    p = _distribuicao(tamanhos, alfa)
    xs, ys = [], []
    for um, up in zip(u_mod, u_pos):
        i = escolher_por_uniforme(p, um)
        contagens[nomes[i]] += 1
        d = modulos[nomes[i]]
        j = min(int(up * (len(d) - ctx - 1)), len(d) - ctx - 2)
        xs.append(d[j:j + ctx])
        ys.append(d[j + 1:j + ctx + 1])
    return torch.stack(xs), torch.stack(ys)


def treinar(cond, seed, cfg, val, modulos, nomes, tamanhos, estado,
            uniformes, torch, F, base):
    torch.manual_seed(seed)
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"],
                              cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    assert next(modelo.parameters()).dtype == torch.float32
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2],
          "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2],
          "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    traj = trajetoria_condicao(cond, cfg["passos"])
    u_mod, u_pos = uniformes
    contagens = Counter()
    losses = []
    t0 = time.perf_counter()
    for t in range(cfg["passos"]):
        x, y = lote_passo(modulos["treino"], nomes, tamanhos, cfg["ctx"],
                          traj[t], u_mod[t], u_pos[t], contagens, torch)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item())
        losses.append(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    return {
        "condicao": cond["nome"], "tipo": cond["tipo"],
        "alfa_fixo": cond["alfa_fixo"], "seed": seed,
        "alfa_medio": round(sum(traj) / len(traj), 6),
        "loss_validacao_final": round(v, 4),
        "tempo_s": round(dt, 2),
        "throughput_tokens_s": round(
            cfg["passos"] * cfg["batch"] * cfg["ctx"] / dt, 1),
        "loss_treino_media": round(sum(losses) / len(losses), 4),
        "loss_treino_ultimo_passo": round(losses[-1], 4),
        "modulos_distintos_amostrados": len(contagens),
        "sequencias_amostradas": sum(contagens.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true",
                    help="gera manifesto unico sem treinar e sai")
    ap.add_argument("--manifesto", default=None,
                    help="manifesto do preflight (obrigatorio p/ treinar)")
    args = ap.parse_args()
    import exp0003 as base
    _, val, corpus, modulos = base.carregar_corpus()
    nomes = sorted(modulos["treino"])
    tamanhos = [len(modulos["treino"][n]) for n in nomes]
    if args.preflight:
        man = construir_manifesto(nomes, tamanhos, corpus["hash_global"])
        Path("alfa-passo-confirmacao-manifesto.json").write_text(
            json.dumps(man, indent=2, ensure_ascii=False))
        print(f"PREFLIGHT modulos={len(nomes)} "
              f"alfa_eff_AP4={man['alfa_eff']['AP4-linear-subida']} "
              f"alfa_eff_AP6={man['alfa_eff']['AP6-degrau-subida']} "
              f"hash={man['hash_manifesto_sha256']}", flush=True)
        return
    if not args.manifesto:
        raise SystemExit("ABORTA: treinar sem manifesto do preflight")
    man = json.loads(Path(args.manifesto).read_text())
    try:
        effs = verificar_manifesto(man, nomes, tamanhos,
                                   corpus["hash_global"])
    except ValueError as e:
        raise SystemExit(f"ABORTA antes de treinar: {e}")
    import torch
    import torch.nn.functional as F
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8,
               passos=PASSOS)
    seed = int(os.environ.get("SEED", str(SEED_INICIAL)))
    assert SEED_INICIAL <= seed < SEED_INICIAL + N_FORMULA, seed
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"],
                          cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    condicoes = montar_condicoes(effs["AP4-linear-subida"],
                                 effs["AP6-degrau-subida"])
    ordem = ordem_da_seed(seed, condicoes)
    uniformes = uniformes_da_seed(seed, cfg["passos"], cfg["batch"])
    res = []
    for pos, c in enumerate(ordem):
        try:
            r = treinar(c, seed, cfg, val, modulos, nomes, tamanhos,
                        estado, uniformes, torch, F, base)
        except Exception as e:  # erro numa condicao nao apaga as outras
            r = {"condicao": c["nome"], "tipo": c["tipo"], "seed": seed,
                 "erro": f"{type(e).__name__}: {e}"}
        r["posicao_ordem"] = pos
        res.append(r)
    res.sort(key=lambda r: r["condicao"])
    Path("alfa-passo-confirmacao.json").write_text(json.dumps({
        "experimento": "ALFA-PASSO-CONFIRMACAO-600", "cientifico": False,
        "seed": seed, "config": cfg,
        "manifesto_preflight": {
            "hash_manifesto_sha256": man["hash_manifesto_sha256"],
            "corpus_hash_global": man["corpus_hash_global"],
            "alfa_eff": man["alfa_eff"]},
        "ordem_execucao": [c["nome"] for c in ordem],
        "resultados": res,
    }, indent=2, ensure_ascii=False))
    for r in res:
        print(f"{r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
