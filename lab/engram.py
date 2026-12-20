"""Engram-Lite screening (preparado 2026-12-20, nao lancado). Ver FREEZE.md.
3 bracos mesmo job: denso, engram, placebo-lookup.
Seeds 700-711, 600 passos, total ~21,4M constante, alfa 0,1, lr 1e-3.
Engram: ngramas 2-4 terminando em t (causal), 2 hashes/ordem,
tabelas 16384x16 (6 tabelas = 1.572.864 params), gate sigmoid por
dimensao recuperada, projecao 96->384, inserido apos o bloco 2.
Params das tabelas+gate+proj retirados do FFN (1536->1358 em todos
os blocos): total engram = denso + 4.488 (+0,021%, declarado).
Placebo: ids aleatorios uniformes, mesmas tabelas/gate/proj/compute,
sem informacao de ngrama -- isola lookup/memoria de params extra.
Tabelas com SparseAdam (update esparso, como Engram real); resto AdamW.
Metrica primaria: loss validacao = nats/byte (vocab byte 256)."""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import exp0003 as base
from alfa_confirm import lote

PARAMS_DENSO = 21_441_792
ALFA, LR, PASSOS = 0.1, 1e-3, 600
SEEDS = list(range(700, 712))
BRACOS = ["denso", "engram", "placebo"]
ORDENS = (2, 3, 4)
HASHES = 2
ENTRADAS, DIM_TAB = 16384, 16
RECUP = len(ORDENS) * HASHES * DIM_TAB  # 96
FF_DENSO, FF_ENGRAM = 1536, 1358
PRIMO = 2147483647
SEMENTES_HASH = (0x9E3779B1, 0x85EBCA6B)


def params_engram():
    tabelas = len(ORDENS) * HASHES * ENTRADAS * DIM_TAB
    proj = RECUP * 384 + 384
    gate = 384 * RECUP + RECUP
    retirado_ffn = (FF_DENSO - FF_ENGRAM) * 769 * 12
    return {"tabelas": tabelas, "proj": proj, "gate": gate,
            "retirado_ffn": retirado_ffn,
            "total": PARAMS_DENSO + tabelas + proj + gate - retirado_ffn}


def codigos_ngrama(x):
    """Codigo polinomial do ngrama terminando em t, por ordem. Causal:
    so tokens <= t; posicoes sem passado completo usam prefixo disponivel
    com marcador de inicio (257) -- nunca token futuro."""
    B, T = x.shape
    xp = F.pad(x + 1, (3, 0), value=257)  # marcador inicio
    codigos = []
    for n in ORDENS:
        c = torch.zeros(B, T, dtype=torch.int64)
        for i in range(n):
            c = (c * 258 + xp[:, 3 - i:3 - i + T]) % PRIMO
        codigos.append(c)
    return codigos


def ids_hash(x):
    """[B,T,6] ids de tabela: ordem maior x hash."""
    cols = []
    for c in codigos_ngrama(x):
        for s in SEMENTES_HASH:
            h = ((c ^ s) * 2654435761) % PRIMO
            cols.append((h >> 8) % ENTRADAS)
    return torch.stack(cols, dim=-1)


class Engram(nn.Module):
    def __init__(self):
        super().__init__()
        self.tabelas = nn.ModuleList(
            nn.Embedding(ENTRADAS, DIM_TAB, sparse=True)
            for _ in range(len(ORDENS) * HASHES))
        self.proj = nn.Linear(RECUP, 384)
        self.gate = nn.Linear(384, RECUP)
        for t in self.tabelas:
            nn.init.normal_(t.weight, std=0.02)

    def forward(self, h, x, placebo=False, ger=None):
        if placebo:
            ids = torch.randint(ENTRADAS, (*x.shape, len(self.tabelas)),
                                generator=ger)
        else:
            ids = ids_hash(x)
        rec = torch.cat([self.tabelas[i](ids[..., i])
                         for i in range(len(self.tabelas))], dim=-1)
        g = torch.sigmoid(self.gate(h))
        return h + self.proj(g * rec)


class Bloco(nn.Module):
    def __init__(self, d, cabecas, ff):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.atn = nn.MultiheadAttention(d, cabecas, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(),
                                 nn.Linear(ff, d))

    def forward(self, x, mascara):
        h = self.ln1(x)
        x = x + self.atn(h, h, h, attn_mask=mascara, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Modelo(nn.Module):
    def __init__(self, braco, cfg):
        super().__init__()
        self.braco = braco
        self.ger_placebo = None
        d, ctx = cfg["d"], cfg["ctx"]
        ff = FF_DENSO if braco == "denso" else FF_ENGRAM
        self.emb = nn.Embedding(256, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocos = nn.ModuleList(
            Bloco(d, cfg["cabecas"], ff) for _ in range(cfg["camadas"]))
        self.engram = Engram() if braco != "denso" else None
        self.ln_f = nn.LayerNorm(d)
        self.saida = nn.Linear(d, 256, bias=False)
        self.saida.weight = self.emb.weight
        self.apply(self._iniciar)

    @staticmethod
    def _iniciar(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding) and not m.sparse:
            nn.init.normal_(m.weight, std=0.02)

    def carregar_backbone(self, estado):
        """Init emparelhada: copia do denso, FFN fatiado p/ 1358."""
        proprio = self.state_dict()
        for nome, tensor in estado.items():
            if nome not in proprio:
                continue
            alvo = proprio[nome]
            if tensor.shape == alvo.shape:
                alvo.copy_(tensor)
            elif tensor.dim() == 2:  # mlp.0 [ff,d] ou mlp.2 [d,ff]
                alvo.copy_(tensor[:alvo.size(0), :alvo.size(1)])
            elif tensor.dim() == 1:
                alvo.copy_(tensor[:alvo.size(0)])
        self.load_state_dict(proprio)

    def forward(self, x):
        T = x.size(1)
        mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = self.emb(x) + self.pos(torch.arange(T))
        for i, bloco in enumerate(self.blocos):
            h = bloco(h, mascara)
            if i == 1 and self.engram is not None:
                h = self.engram(h, x, placebo=self.braco == "placebo",
                                ger=self.ger_placebo)
        return self.saida(self.ln_f(h))


def microbench_lookup(reps=200):
    """Tempo lookup+hash CPU, forma real 8x128. Sem treinar."""
    torch.manual_seed(0)
    eng = Engram()
    x = torch.randint(256, (8, 128))
    h = torch.randn(8, 128, 384)
    with torch.no_grad():
        for _ in range(10):
            eng(h, x)
        t0 = time.perf_counter()
        for _ in range(reps):
            eng(h, x)
        dt = (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            ids_hash(x)
        dt_hash = (time.perf_counter() - t0) / reps
    return {"engram_forward_ms": round(dt * 1000, 3),
            "hash_ms": round(dt_hash * 1000, 3), "reps": reps}


def estatisticas_colisao(modulos):
    """Amostra deterministica treino: codigos distintos vs entradas
    usadas por tabela; colisao = 1 - entradas/codigos distintos."""
    ger = torch.Generator().manual_seed(123)
    cont = Counter()
    xs, _ = lote(modulos["treino"], 64, 128, ger, ALFA, cont)
    saida = {}
    for oi, c in enumerate(codigos_ngrama(xs)):
        distintos = len(torch.unique(c))
        for hi, s in enumerate(SEMENTES_HASH):
            ids = (((c ^ s) * 2654435761) % PRIMO >> 8) % ENTRADAS
            usadas = len(torch.unique(ids))
            saida[f"ordem{ORDENS[oi]}_hash{hi}"] = {
                "codigos_distintos": distintos, "entradas_usadas": usadas,
                "colisao": round(1 - usadas / max(distintos, 1), 4)}
    return saida


def treinar(braco, seed, cfg, val, modulos, estado):
    torch.manual_seed(seed + 777)  # tabelas/gate/proj: mesma init engram/placebo
    modelo = Modelo(braco, cfg)
    modelo.carregar_backbone(estado)
    if braco == "placebo":
        modelo.ger_placebo = torch.Generator().manual_seed(seed + 999)
    n_param = sum(p.numel() for p in modelo.parameters())
    tabelas = list(modelo.engram.tabelas.parameters()) \
        if modelo.engram is not None else []
    ids_tab = {id(p) for p in tabelas}
    densos = [p for p in modelo.parameters() if id(p) not in ids_tab]
    com = [p for p in densos if p.dim() >= 2]
    sem = [p for p in densos if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1},
         {"params": sem, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    opt_tab = torch.optim.SparseAdam(tabelas, lr=LR, betas=(0.9, 0.95)) \
        if tabelas else None
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    t0 = time.perf_counter()
    for _ in range(PASSOS):
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"],
                    ger, ALFA, contagens)
        loss = F.cross_entropy(modelo(x).reshape(-1, 256), y.reshape(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        if opt_tab:
            opt_tab.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(densos, 1.0)
        opt.step()
        if opt_tab:
            opt_tab.step()
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    return {"condicao": braco, "seed": seed, "passos": PASSOS,
            "params": n_param, "loss_validacao_nats_byte": round(v, 4),
            "tempo_s": round(dt, 2), "tempo_passo_ms": round(dt / PASSOS * 1000, 2)}


def analisar(resultados):
    """Gates mecanizados sobre artefactos de todas as seeds."""
    por = {}
    for r in resultados:
        por.setdefault(r["condicao"], {})[r["seed"]] = r
    seeds = sorted(set.intersection(*[set(v) for v in por.values()])) \
        if len(por) == len(BRACOS) else []

    def diff(a, b):
        ds = [por[a][s]["loss_validacao_nats_byte"]
              - por[b][s]["loss_validacao_nats_byte"] for s in seeds]
        return {"media": round(sum(ds) / len(ds), 4) if ds else None,
                "vitorias": sum(1 for d in ds if d < 0), "n": len(ds)}

    d_denso, d_placebo = diff("engram", "denso"), diff("engram", "placebo")
    tempos = {b: sum(por[b][s]["tempo_passo_ms"] for s in seeds) / len(seeds)
              for b in BRACOS} if seeds else {}
    razao = tempos.get("engram", 0) / tempos["denso"] if tempos else None
    avanca = (d_denso["media"] is not None and d_denso["media"] <= -0.01
              and d_denso["vitorias"] >= 8
              and d_placebo["media"] <= -0.01 and razao <= 1.10)
    return {"seeds": seeds, "engram_vs_denso": d_denso,
            "engram_vs_placebo": d_placebo, "tempo_passo_ms_medio": tempos,
            "razao_tempo_engram_denso": round(razao, 3) if razao else None,
            "avanca": avanca}


def main():
    torch.set_num_threads(2)
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "700"))
    assert seed in SEEDS, f"seed {seed} fora de 700-711"
    torch.manual_seed(seed)
    m0 = Modelo("denso", cfg)
    assert sum(p.numel() for p in m0.parameters()) == PARAMS_DENSO
    estado = copy.deepcopy(m0.state_dict())
    rot = seed % len(BRACOS)
    ordem = BRACOS[rot:] + BRACOS[:rot]
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, cfg, val, modulos, estado))
        except Exception as e:
            res.append({"condicao": braco, "seed": seed,
                        "erro": f"{type(e).__name__}: {e}"})
    Path("engram.json").write_text(json.dumps({
        "experimento": "ENGRAM-LITE-SCREENING", "seed": seed, "ordem": ordem,
        "config": {**cfg, "alfa": ALFA, "lr": LR, "passos": PASSOS},
        "params_engram": params_engram(), "corpus_hash": corpus["hash_global"],
        "microbench": microbench_lookup(),
        "colisoes_amostra": estatisticas_colisao(modulos),
        "resultados": res}, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_nats_byte']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
