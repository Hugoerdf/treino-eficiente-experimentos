"""Screening F (preparado, NAO lancado) — F5/F7/F3 vs controlos.

Matriz congelada em FREEZE.md: condicoes [alfa-0.5 (controlo),
F1 (controlo), F3, F5, F7] x seeds novas 104-111 (1 job por seed,
condicoes sequenciais no mesmo runner, ordem rodada por seed),
100 passos, batch 8, ctx 128, modelo 21,4M (d384, 12 camadas,
6 cabecas), AdamW lr 1e-3 constante sem scheduler/warmup, betas
0.9/0.95, wd 0.1 matrizes/0 resto, clip 1.0. Mesma inicializacao e
mesmo gerador de amostragem (seed+100000) por seed em todas as
condicoes. Metrica primaria: loss de validacao fixa (base.avaliar,
janelas fixas seed 1234). Estimadores so com treino ate ao passo
anterior; overhead do estimador cronometrado e incluido no tempo.
Equacoes exatas: f_politicas.py + FREEZE.md.

Contrato E (ChatGPT 2026-12-20): aquecimento de 2 passos ADICIONAIS
aos 100, uma vez por job/seed, modelo/otimizador/gerador (seed 999)
descartaveis — nao conta no orcamento de nenhuma condicao nem em
nenhum tempo de condicao. Orcamento de otimizacao identico nas 5
condicoes: 100 passos x batch 8 x ctx 128 = 800 sequencias. Por
condicao: modelo novo da mesma inicializacao da seed (deepcopy),
otimizador novo (momentos a zero), controlador de selecao a zeros,
estimador F7 novo, RNG de selecao reinicializado (seed+100000, CRN:
mesma stream em todas as condicoes; cada passo consome 1 multinomial
+ 8 randint, qualquer que seja a condicao). RNG de selecao separado
do RNG global (inicializacao, seed) e do de avaliacao (seed 1234,
janelas fixas). Nenhum estado atravessa condicoes.
"""
import copy, hashlib, json, math, os, time
from pathlib import Path

import torch
import torch.nn.functional as F

import exp0003 as base
import f_politicas as pol

PARAMS = 21_441_792
CONDICOES = ["alfa-0.5", "F1", "F3", "F5", "F7"]
CFG = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8, passos=100)


def lote_com_probs(modulos_treino, nomes, probs, batch, ctx, ger):
    """Amostra batch sequencias segundo probs (lista, ordem = nomes).
    Devolve x, y, indices dos modulos. Consome o gerador sempre da
    mesma forma (1 multinomial + batch randint), qualquer que seja a
    condicao — pareamento do RNG entre condicoes."""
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


def probabilidades(condicao, tamanhos, u_bruta, u_norm, n, s, estimador):
    """(probs, diagnostico) usando so estado anterior ao passo."""
    if condicao == "alfa-0.5":
        return pol.probs_alfa(tamanhos), {}
    if condicao == "F1":
        return pol.probs_f1(n, s), {}
    if condicao == "F3":
        return pol.probs_f3(tamanhos, u_norm, n, CFG["ctx"]), {}
    if condicao == "F5":
        p, score = pol.probs_f5(tamanhos, u_bruta, n, s, CFG["ctx"])
        return p, {"score_min": min(score), "score_max": max(score)}
    if condicao == "F7":
        p, b = estimador.probs(tamanhos, n, CFG["ctx"])
        return p, {"beneficio_min": min(b), "beneficio_max": max(b),
                   "beneficio_media": sum(b) / len(b)}
    raise ValueError(condicao)


def treinar(condicao, seed, val, modulos, nomes, tamanhos, u_bruta,
            u_norm, estado, tempo_precomputo):
    modelo = base.Transformer(CFG["d"], CFG["camadas"], CFG["cabecas"],
                              CFG["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1},
         {"params": sem, "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    selecao = pol.EstadoSelecao(len(nomes))
    n = selecao.n  # referencia viva; so muda em selecao.registar()
    estimador = pol.EstimadorF7(len(nomes)) if condicao == "F7" else None
    overhead = 0.0
    loss_inicial = loss_final = None
    diag = {}
    t0 = time.perf_counter()
    for passo in range(CFG["passos"]):
        # selecao do passo t so ve informacao dos passos < t
        s = selecao.s
        assert s == passo * CFG["batch"]
        if condicao == "F7":
            assert estimador.m == n  # cada selecao passada deu 1 loss
        te = time.perf_counter()
        probs, diag = probabilidades(condicao, tamanhos, u_bruta, u_norm,
                                     n, s, estimador)
        overhead += time.perf_counter() - te
        x, y, indices = lote_com_probs(modulos["treino"], nomes, probs,
                                       CFG["batch"], CFG["ctx"], ger)
        logits = modelo(x)
        if condicao == "F7":
            # loss por sequencia (mesma media; alimenta o estimador
            # DEPOIS do passo). Overhead desta agregacao conta na F7.
            te = time.perf_counter()
            por_token = F.cross_entropy(
                logits.view(-1, 256), y.view(-1), reduction="none")
            por_seq = por_token.view(CFG["batch"], CFG["ctx"]).mean(dim=1)
            loss = por_seq.mean()
            losses_seq = por_seq.detach().tolist()
            overhead += time.perf_counter() - te
        else:
            loss = F.cross_entropy(logits.view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item())
        if passo == 0:
            loss_inicial = loss.item()
        loss_final = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        selecao.registar(indices)
        if condicao == "F7":
            te = time.perf_counter()
            estimador.atualizar(indices, losses_seq)
            overhead += time.perf_counter() - te
    tempo_treino = time.perf_counter() - t0
    v = base.avaliar(modelo, val, CFG["batch"], CFG["ctx"])

    total_seq = selecao.s
    assert total_seq == CFG["passos"] * CFG["batch"] == 800
    realizadas = sorted((ni / total_seq for ni in n if ni > 0),
                        reverse=True)
    entropia = -sum(p * math.log(p) for p in realizadas)
    r = pol.exposicao(n, tamanhos, CFG["ctx"])
    # custo standalone: F3/F5 pagam sozinhas o precomputo da novidade
    pre = tempo_precomputo if condicao in ("F3", "F5") else 0.0
    tempo_standalone = tempo_treino + pre
    res = {
        "condicao": condicao, "seed": seed,
        "loss_validacao_final": round(v, 6),
        "loss_treino_inicial": round(loss_inicial, 6),
        "loss_treino_final": round(loss_final, 6),
        "tempo_treino_s": round(tempo_treino, 3),
        "overhead_estimador_s": round(overhead, 4),
        "overhead_estimador_pct": round(100 * overhead / tempo_treino, 3),
        "tempo_precomputo_alocado_s": round(pre, 3),
        "tempo_standalone_s": round(tempo_standalone, 3),
        "throughput_seq_s": round(total_seq / tempo_standalone, 2),
        "throughput_tokens_s": round(total_seq * CFG["ctx"]
                                     / tempo_standalone, 1),
        "modulos_distintos_amostrados": sum(1 for ni in n if ni > 0),
        "modulos_treino": len(nomes),
        "entropia_realizada_nats": round(entropia, 4),
        "top10_realizado": round(sum(realizadas[:10]), 4),
        "modulos_r_ge_1": sum(1 for ri in r if ri >= 1.0),
        "diagnostico_final": {k: round(vv, 6) for k, vv in diag.items()},
    }
    if condicao == "F7":
        res["f7_modulos_com_historico"] = sum(
            1 for mi in estimador.m if mi > 0)
        res["f7_l_global_final"] = round(estimador.l_global, 6)
    return res


def aquecer(modulos, nomes, tamanhos, estado):
    """2 passos descartaveis ADICIONAIS aos 100 de cada condicao, uma
    vez por job antes das condicoes (modelo/otimizador/gerador seed
    999 proprios, deepcopy do estado inicial). Nao conta no orcamento
    de otimizacao de nenhuma condicao nem em nenhum tempo de condicao;
    nao toca controlador, estimador nem RNG de selecao das condicoes.
    Duracao registada a parte."""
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
                                 CFG["batch"], CFG["ctx"], ger)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return time.perf_counter() - t0


def main():
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "104"))
    assert 104 <= seed <= 111, "seed fora da matriz congelada 104-111"
    nomes = sorted(modulos["treino"])
    tamanhos = [len(modulos["treino"][m]) for m in nomes]

    t0 = time.perf_counter()
    # modulos sao tensores long de bytes; converter p/ bytes crus (treino)
    u_bruta = pol.novidade_4gramas(
        [modulos["treino"][m].to(torch.uint8).numpy().tobytes()
         for m in nomes])
    tempo_precomputo = time.perf_counter() - t0
    u_norm = pol.normalizar_minmax(u_bruta)

    torch.manual_seed(seed)
    m0 = base.Transformer(CFG["d"], CFG["camadas"], CFG["cabecas"],
                          CFG["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())

    tempo_aquecimento = aquecer(modulos, nomes, tamanhos, estado)
    rot = seed % len(CONDICOES)
    ordem = CONDICOES[rot:] + CONDICOES[:rot]
    res = [treinar(c, seed, val, modulos, nomes, tamanhos, u_bruta,
                   u_norm, estado, tempo_precomputo) for c in ordem]
    res.sort(key=lambda r: CONDICOES.index(r["condicao"]))
    def _hash_ficheiro(nome):
        caminho = Path(__file__).with_name(nome)
        return (hashlib.sha256(caminho.read_bytes()).hexdigest()
                if caminho.exists() else None)

    Path("f-screening.json").write_text(json.dumps({
        "experimento": "F-SCREENING",
        "cientifico": False, "seed": seed,
        "ordem_execucao": ordem, "config": CFG,
        "constantes_politicas": pol.CONSTANTES,
        "hash_config": pol.sha256_json(
            {"cfg": CFG, "condicoes": CONDICOES,
             "constantes": pol.CONSTANTES}),
        "hash_inventario_modulos": pol.hash_inventario(
            nomes, tamanhos, u_bruta),
        "inventario_modulos": [
            {"nome": m, "bytes": b, "u": round(u, 6)}
            for m, b, u in zip(nomes, tamanhos, u_bruta)],
        "hash_f_politicas_py": _hash_ficheiro("f_politicas.py"),
        "hash_f_screening_py": _hash_ficheiro("f_screening.py"),
        "orcamento_por_condicao": {
            "passos_otimizacao": CFG["passos"], "batch": CFG["batch"],
            "ctx": CFG["ctx"], "sequencias": 800,
            "tokens_alvo": 800 * CFG["ctx"]},
        "aquecimento": {"passos": 2, "adicionais_aos_100": True,
                        "uma_vez_por_job": True, "seed_gerador": 999,
                        "conta_no_orcamento_condicao": False},
        "rng": {"inicializacao_seed": seed,
                "selecao_seed": seed + 100000,
                "avaliacao_seed": 1234},
        "corpus_hash_global": corpus.get("hash_global"),
        "tempo_precomputo_novidade_s": round(tempo_precomputo, 3),
        "tempo_aquecimento_s": round(tempo_aquecimento, 3),
        "novidade_u_min": round(min(u_bruta), 6),
        "novidade_u_max": round(max(u_bruta), 6),
        "resultados": res,
    }, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              f"loss={r['loss_validacao_final']} "
              f"tempo={r['tempo_treino_s']} "
              f"overhead={r['overhead_estimador_s']}", flush=True)


if __name__ == "__main__":
    main()
