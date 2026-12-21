"""PLE-lite screening (preparado 2026-12-20, nao lancado). Ver FREEZE.md.
Per-Layer Embeddings estilo Gemma 3n, simplificado: cada camada tem
tabela propria token->128 dims, gate sigmoid a partir do hidden e
projecao 128->384 somada ao residual apos o bloco.
3 bracos mesmo job: denso, ple, placebo.
Seeds 1100-1111, 600 passos, total ~21,4M constante, alfa 0,1, lr 1e-3.
Params PLE (tabelas 393.216 + proj 594.432 + gate 591.360 = 1.579.008)
retirados do FFN (1536->1365 em todos os blocos, -1.577.988):
total ple = denso + 1.020 (+0,0048%, declarado).
Compute: PLE adiciona 1,18M MAC/token, FFN removido tira 1,58M --
iso-params e compute liquido ligeiramente menor, declarado.
Placebo: ids aleatorios uniformes por posicao/camada, mesmas
tabelas/gate/proj/compute, zero identidade do token -- isola o
mecanismo de params/compute extra.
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
SEEDS = list(range(1100, 1112))
BRACOS = ["denso", "ple", "placebo"]
VOCAB, D, CAMADAS = 256, 384, 12
DIM_PLE = 128
FF_DENSO, FF_PLE = 1536, 1365


def params_ple():
    tabelas = CAMADAS * VOCAB * DIM_PLE
    proj = CAMADAS * (DIM_PLE * D + D)
    gate = CAMADAS * (D * DIM_PLE + DIM_PLE)
    retirado_ffn = (FF_DENSO - FF_PLE) * 769 * CAMADAS
    return {"tabelas": tabelas, "proj": proj, "gate": gate,
            "retirado_ffn": retirado_ffn,
            "total": PARAMS_DENSO + tabelas + proj + gate - retirado_ffn,
            "mac_ple_token": CAMADAS * 2 * D * DIM_PLE,
            "mac_ffn_removido_token": CAMADAS * 2 * D * (FF_DENSO - FF_PLE)}


class PLE(nn.Module):
    """Uma tabela + gate + proj por camada (nao partilhados)."""

    def __init__(self):
        super().__init__()
        self.tabelas = nn.ModuleList(
            nn.Embedding(VOCAB, DIM_PLE) for _ in range(CAMADAS))
        self.proj = nn.ModuleList(
            nn.Linear(DIM_PLE, D) for _ in range(CAMADAS))
        self.gate = nn.ModuleList(
            nn.Linear(D, DIM_PLE) for _ in range(CAMADAS))
        for t in self.tabelas:
            nn.init.normal_(t.weight, std=0.02)

    def forward(self, h, x, camada, placebo=False, ger=None):
        if placebo:
            ids = torch.randint(VOCAB, x.shape, generator=ger)
        else:
            ids = x
        e = self.tabelas[camada](ids)
        g = torch.sigmoid(self.gate[camada](h))
        return h + self.proj[camada](g * e)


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
        ff = FF_DENSO if braco == "denso" else FF_PLE
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocos = nn.ModuleList(
            Bloco(d, cfg["cabecas"], ff) for _ in range(cfg["camadas"]))
        self.ple = PLE() if braco != "denso" else None
        self.ln_f = nn.LayerNorm(d)
        self.saida = nn.Linear(d, VOCAB, bias=False)
        self.saida.weight = self.emb.weight
        self.apply(self._iniciar)

    @staticmethod
    def _iniciar(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def carregar_backbone(self, estado):
        """Init emparelhada: copia do denso, FFN fatiado p/ 1365."""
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
            if self.ple is not None:
                h = self.ple(h, x, i, placebo=self.braco == "placebo",
                             ger=self.ger_placebo)
        return self.saida(self.ln_f(h))


def microbench_ple(reps=200):
    """Tempo PLE 12 camadas CPU, forma real 8x128. Sem treinar."""
    torch.manual_seed(0)
    ple = PLE()
    x = torch.randint(VOCAB, (8, 128))
    h = torch.randn(8, 128, D)
    with torch.no_grad():
        for _ in range(10):
            for i in range(CAMADAS):
                h = ple(h, x, i)
        t0 = time.perf_counter()
        for _ in range(reps):
            for i in range(CAMADAS):
                h = ple(h, x, i)
        dt = (time.perf_counter() - t0) / reps
    return {"ple_12camadas_ms": round(dt * 1000, 3), "reps": reps}


def treinar(braco, seed, cfg, val, modulos, estado):
    torch.manual_seed(seed + 777)  # PLE: mesma init ple/placebo
    modelo = Modelo(braco, cfg)
    modelo.carregar_backbone(estado)
    if braco == "placebo":
        modelo.ger_placebo = torch.Generator().manual_seed(seed + 999)
    n_param = sum(p.numel() for p in modelo.parameters())
    com = [p for p in modelo.parameters() if p.dim() >= 2]
    sem = [p for p in modelo.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1},
         {"params": sem, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    t0 = time.perf_counter()
    for _ in range(PASSOS):
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"],
                    ger, ALFA, contagens)
        loss = F.cross_entropy(modelo(x).reshape(-1, VOCAB), y.reshape(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
    dt = time.perf_counter() - t0
    v = base.avaliar(modelo, val, cfg["batch"], cfg["ctx"])
    return {"condicao": braco, "seed": seed, "passos": PASSOS,
            "params": n_param, "loss_validacao_nats_byte": round(v, 4),
            "tempo_s": round(dt, 2),
            "tempo_passo_ms": round(dt / PASSOS * 1000, 2)}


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

    d_denso, d_placebo = diff("ple", "denso"), diff("ple", "placebo")
    tempos = {b: sum(por[b][s]["tempo_passo_ms"] for s in seeds) / len(seeds)
              for b in BRACOS} if seeds else {}
    razao = tempos.get("ple", 0) / tempos["denso"] if tempos else None
    avanca = (d_denso["media"] is not None and d_denso["media"] <= -0.01
              and d_denso["vitorias"] >= 8
              and d_placebo["media"] <= -0.01
              and d_placebo["vitorias"] >= 8 and razao <= 1.10)
    return {"seeds": seeds, "ple_vs_denso": d_denso,
            "ple_vs_placebo": d_placebo, "tempo_passo_ms_medio": tempos,
            "razao_tempo_ple_denso": round(razao, 3) if razao else None,
            "avanca": avanca}


def main():
    torch.set_num_threads(2)
    cfg = dict(d=D, camadas=CAMADAS, cabecas=6, ctx=128, batch=8)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "1100"))
    assert seed in SEEDS, f"seed {seed} fora de 1100-1111"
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
    Path("ple.json").write_text(json.dumps({
        "experimento": "PLE-LITE-SCREENING", "seed": seed, "ordem": ordem,
        "config": {**cfg, "alfa": ALFA, "lr": LR, "passos": PASSOS,
                   "dim_ple": DIM_PLE},
        "params_ple": params_ple(), "corpus_hash": corpus["hash_global"],
        "microbench": microbench_ple(),
        "resultados": res}, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_nats_byte']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
