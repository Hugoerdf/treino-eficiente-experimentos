"""Combo memoria fatorial 2^3 (preparado 2026-12-21, nao lancado).
Engram (E) x PLE (P) x nGPT-ELR (N): denso, E, P, N, EP, EN, PN, EPN.
Seeds novas 1700-1711, 600 passos, alfa amostragem 0,1, lr 1e-3,
corpo d=384/12 camadas/6 cabecas/ctx128/batch8/vocab byte 256.
Iso-params aprox: memoria paga com FFN mais estreito em todos os
blocos (tabela FF abaixo, diffs <=0,021% exceto N -0,154% = receita
original nGPT ff=1536). Mesma init backbone (fatiada), mesmos lotes
por seed, init Engram/PLE identica em todos os bracos que os tem.
2 grupos por seed p/ caber no timeout: A=denso,E,P,EP;
B=denso(ancora repetida),N,EN,PN,EPN. Loss emparelha por seed entre
grupos; tempo normaliza pela ancora densa do mesmo job.
Metrica primaria: loss validacao nats/byte, avaliacao unica
16 lotes seed 1234 igual p/ todos (a do nGPT-Lite).
Reutiliza engram.py/ple.py/ngpt.py (2026-12-20) sem os alterar."""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base
    from alfa_confirm import lote
except ImportError:  # testes locais sem torch: so funcoes puras
    torch = nn = F = base = lote = None

PARAMS_DENSO = 21_441_792
ALFA, LR, PASSOS = 0.1, 1e-3, 600
SEEDS = list(range(1700, 1712))
D, CAMADAS, CABECAS, CTX, VOCAB = 384, 12, 6, 128, 256
DH = D // CABECAS
# braco -> (engram, ple, ngpt, ff)
BRACOS = {
    "denso": (0, 0, 0, 1536), "E": (1, 0, 0, 1358),
    "P": (0, 1, 0, 1365), "N": (0, 0, 1, 1536),
    "EP": (1, 1, 0, 1186), "EN": (1, 0, 1, 1361),
    "PN": (0, 1, 1, 1368), "EPN": (1, 1, 1, 1190),
}
GRUPOS = {"A": ["denso", "E", "P", "EP"],
          "B": ["denso", "N", "EN", "PN", "EPN"]}
# Engram (identico engram.py)
ORDENS, HASHES, ENTRADAS, DIM_TAB = (2, 3, 4), 2, 16384, 16
RECUP = len(ORDENS) * HASHES * DIM_TAB  # 96
PRIMO = 2147483647
SEMENTES_HASH = (0x9E3779B1, 0x85EBCA6B)
DIM_PLE = 128
# nGPT-ELR (identico ngpt.py)
ALFA_A0, ALFA_M0 = 0.25, 0.37
S_QK0, S_U0, S_Z0 = 8.0, math.sqrt(D), 10.0


def params_braco(nome):
    """Conta pura (sem torch), conferida contra o modelo no treino."""
    e, p, n, ff = BRACOS[nome]
    eng = 6 * ENTRADAS * DIM_TAB + (RECUP * D + D) + (D * RECUP + RECUP)
    ple = CAMADAS * (VOCAB * DIM_PLE + DIM_PLE * D + D + D * DIM_PLE + DIM_PLE)
    if n:
        corpo = (CAMADAS * (4 * D * D + 2 * D * ff) + (VOCAB + CTX) * D
                 + CAMADAS * 2 * D + CAMADAS * (ff + CABECAS) + 1)
    else:
        corpo = PARAMS_DENSO + (ff - 1536) * 769 * CAMADAS
    return corpo + (eng if e else 0) + (ple if p else 0)


def analisar(resultados):
    """Gates mecanizados. resultados: lista de dicts condicao/seed/
    loss_validacao/tempo_passo_ms (ancora B vem condicao denso-ancora)."""
    por = {}
    for r in resultados:
        if "erro" not in r:
            por.setdefault(r["condicao"], {})[r["seed"]] = r
    nomes = list(BRACOS)
    seeds = sorted(set.intersection(*[set(por.get(n, {})) for n in nomes])) \
        if all(n in por for n in nomes) else []

    def diff(a, b):
        ds = [por[a][s]["loss_validacao"] - por[b][s]["loss_validacao"]
              for s in seeds]
        return {"media": round(sum(ds) / len(ds), 4) if ds else None,
                "vitorias": sum(1 for d in ds if d < 0), "n": len(ds)}

    medias = {n: round(sum(por[n][s]["loss_validacao"] for s in seeds)
                       / len(seeds), 4) for n in nomes} if seeds else {}
    # interacao: combo - soma dos efeitos isolados (negativo=sinergia)
    inter = {}
    if seeds:
        m = medias
        inter = {
            "EP": round(m["EP"] - m["E"] - m["P"] + m["denso"], 4),
            "EN": round(m["EN"] - m["E"] - m["N"] + m["denso"], 4),
            "PN": round(m["PN"] - m["P"] - m["N"] + m["denso"], 4),
            "EPN": round(m["EPN"] - m["E"] - m["P"] - m["N"]
                         + 2 * m["denso"], 4)}
    melhor_iso = min(["E", "P", "N"], key=lambda n: medias[n]) if seeds else None
    vs_iso = diff("EPN", melhor_iso) if seeds else {"media": None, "vitorias": 0}
    vs_denso = diff("EPN", "denso") if seeds else {"media": None, "vitorias": 0}
    # tempo normalizado pela ancora do grupo (A: denso, B: denso-ancora)
    ancora = {}
    for s in seeds:
        ancora[s] = por["denso"][s]["tempo_passo_ms"]
    tempos = {}
    if seeds:
        for n in nomes:
            ref = "denso-ancora" if n in GRUPOS["B"] and n != "denso" \
                and "denso-ancora" in por else "denso"
            tempos[n] = round(sum(
                por[n][s]["tempo_passo_ms"] / por[ref][s]["tempo_passo_ms"]
                for s in seeds) / len(seeds), 3)
    avanca = bool(seeds and len(seeds) >= 8
                  and vs_denso["media"] <= -0.01 and vs_denso["vitorias"] >= 8
                  and vs_iso["media"] <= -0.01 and vs_iso["vitorias"] >= 8
                  and tempos.get("EPN", 9) <= 1.15)
    return {"seeds": seeds, "medias": medias, "interacao": inter,
            "melhor_isolado": melhor_iso, "EPN_vs_denso": vs_denso,
            "EPN_vs_melhor_isolado": vs_iso,
            "tempo_relativo_ancora": tempos, "avanca_EPN": avanca}


if torch is not None:
    def norm(x):
        return F.normalize(x, dim=-1)

    def codigos_ngrama(x):
        B, T = x.shape
        xp = F.pad(x + 1, (3, 0), value=257)
        codigos = []
        for n in ORDENS:
            c = torch.zeros(B, T, dtype=torch.int64)
            for i in range(n):
                c = (c * 258 + xp[:, 3 - i:3 - i + T]) % PRIMO
            codigos.append(c)
        return codigos

    def ids_hash(x):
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
            self.proj = nn.Linear(RECUP, D)
            self.gate = nn.Linear(D, RECUP)
            for t in self.tabelas:
                nn.init.normal_(t.weight, std=0.02)

        def forward(self, h, x):
            ids = ids_hash(x)
            rec = torch.cat([self.tabelas[i](ids[..., i])
                             for i in range(len(self.tabelas))], dim=-1)
            return self.proj(torch.sigmoid(self.gate(h)) * rec)

    class PLE(nn.Module):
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

        def forward(self, h, x, camada):
            e = self.tabelas[camada](x)
            g = torch.sigmoid(self.gate[camada](h))
            return self.proj[camada](g * e)

    class BlocoPadrao(nn.Module):
        def __init__(self, ff):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.atn = nn.MultiheadAttention(D, CABECAS, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(D, ff), nn.GELU(),
                                     nn.Linear(ff, D))

        def forward(self, x, mascara):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            return x + self.mlp(self.ln2(x))

    class BlocoNGPT(nn.Module):
        def __init__(self, ff):
            super().__init__()
            self.wq = nn.Parameter(torch.empty(D, D))
            self.wk = nn.Parameter(torch.empty(D, D))
            self.wv = nn.Parameter(torch.empty(D, D))
            self.wo = nn.Parameter(torch.empty(D, D))
            self.wu = nn.Parameter(torch.empty(ff, D))
            self.wd = nn.Parameter(torch.empty(D, ff))
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(S_QK0)))
            self.log_s_u = nn.Parameter(
                torch.full((ff,), math.log(S_U0)))

        def matrizes(self):
            return [self.wq, self.wk, self.wv, self.wo, self.wu, self.wd]

        def atencao(self, h, mascara):
            B, T, _ = h.shape

            def cab(w):
                return norm((h @ w.t()).view(B, T, CABECAS, DH)
                            ).transpose(1, 2)
            q, k, v = cab(self.wq), cab(self.wk), cab(self.wv)
            logits = (q @ k.transpose(-2, -1)) * \
                self.log_s_qk.exp().view(1, CABECAS, 1, 1)
            pesos = F.softmax(logits + mascara, dim=-1)
            saida = (pesos @ v).transpose(1, 2).reshape(B, T, D)
            return norm(saida @ self.wo.t())

        def forward(self, h, mascara):
            h_a = self.atencao(h, mascara)
            h = norm(h + (ALFA_A0 * self.a_a.exp()) * (h_a - h))
            u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
            h_m = norm(u @ self.wd.t())
            return norm(h + (ALFA_M0 * self.a_m.exp()) * (h_m - h))

    class Modelo(nn.Module):
        def __init__(self, nome, seed):
            super().__init__()
            self.nome = nome
            self.tem_e, self.tem_p, self.tem_n, ff = BRACOS[nome]
            self.ff = ff
            if self.tem_n:
                self.emb = nn.Parameter(torch.empty(VOCAB, D))
                self.pos = nn.Parameter(torch.empty(CTX, D))
                self.blocos = nn.ModuleList(
                    BlocoNGPT(ff) for _ in range(CAMADAS))
                self.log_s_z = nn.Parameter(torch.tensor(math.log(S_Z0)))
            else:
                self.emb = nn.Embedding(VOCAB, D)
                self.pos = nn.Embedding(CTX, D)
                self.blocos = nn.ModuleList(
                    BlocoPadrao(ff) for _ in range(CAMADAS))
                self.ln_f = nn.LayerNorm(D)
                self.saida = nn.Linear(D, VOCAB, bias=False)
                self.saida.weight = self.emb.weight
            # init memoria identica entre bracos: seeds proprias
            if self.tem_e:
                torch.manual_seed(seed + 777)
                self.engram = Engram()
            if self.tem_p:
                torch.manual_seed(seed + 888)
                self.ple = PLE()

        def matrizes_ngpt(self):
            ms = [self.emb, self.pos]
            for b in self.blocos:
                ms += b.matrizes()
            return ms

        @torch.no_grad()
        def renormalizar(self):
            for w in self.matrizes_ngpt():
                w.copy_(norm(w))

        def carregar_backbone(self, estado):
            """Init emparelhada do denso ff=1536, fatiando FFN."""
            with torch.no_grad():
                if self.tem_n:
                    self.emb.copy_(estado["emb.weight"])
                    self.pos.copy_(estado["pos.weight"])
                    for i, bloco in enumerate(self.blocos):
                        p = f"blocos.{i}."
                        w = estado[p + "atn.in_proj_weight"]
                        bloco.wq.copy_(w[:D]); bloco.wk.copy_(w[D:2 * D])
                        bloco.wv.copy_(w[2 * D:])
                        bloco.wo.copy_(estado[p + "atn.out_proj.weight"])
                        bloco.wu.copy_(estado[p + "mlp.0.weight"][:self.ff])
                        bloco.wd.copy_(estado[p + "mlp.2.weight"][:, :self.ff])
                    self.renormalizar()
                else:
                    proprio = self.state_dict()
                    for nome, tensor in estado.items():
                        if nome not in proprio:
                            continue
                        alvo = proprio[nome]
                        if tensor.shape == alvo.shape:
                            alvo.copy_(tensor)
                        elif tensor.dim() == 2:
                            alvo.copy_(tensor[:alvo.size(0), :alvo.size(1)])
                        elif tensor.dim() == 1:
                            alvo.copy_(tensor[:alvo.size(0)])
                    self.load_state_dict(proprio)

        def _somar_memoria(self, h, delta):
            return norm(h + delta) if self.tem_n else h + delta

        def forward(self, x):
            T = x.size(1)
            mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
            if self.tem_n:
                h = norm(self.emb[x] + self.pos[:T])
            else:
                h = self.emb(x) + self.pos(torch.arange(T))
            for i, bloco in enumerate(self.blocos):
                h = bloco(h, mascara)
                if i == 1 and self.tem_e:
                    h = self._somar_memoria(h, self.engram(h, x))
                if self.tem_p:
                    h = self._somar_memoria(h, self.ple(h, x, i))
            if self.tem_n:
                return self.log_s_z.exp() * (h @ self.emb.t())
            return self.saida(self.ln_f(h))

    @torch.no_grad()
    def avaliar(modelo, val, batch=8):
        modelo.eval()
        ger = torch.Generator().manual_seed(1234)
        perdas = []
        for _ in range(16):
            x, y = base.lote(val, batch, CTX, ger)
            perdas.append(F.cross_entropy(
                modelo(x).reshape(-1, VOCAB), y.reshape(-1)).item())
        modelo.train()
        return sum(perdas) / len(perdas)

    def treinar(nome, seed, val, modulos, estado):
        modelo = Modelo(nome, seed)
        modelo.carregar_backbone(estado)
        n_param = sum(p.numel() for p in modelo.parameters())
        assert n_param == params_braco(nome), \
            f"{nome}: {n_param} != {params_braco(nome)}"
        tabelas = list(modelo.engram.tabelas.parameters()) \
            if modelo.tem_e else []
        ids_tab = {id(p) for p in tabelas}
        densos = [p for p in modelo.parameters()
                  if id(p) not in ids_tab and p.requires_grad]
        if modelo.tem_n:  # receita nGPT: sem weight decay
            grupos = [{"params": densos, "weight_decay": 0.0}]
        else:
            grupos = [{"params": [p for p in densos if p.dim() >= 2],
                       "weight_decay": 0.1},
                      {"params": [p for p in densos if p.dim() < 2],
                       "weight_decay": 0.0}]
        opt = torch.optim.AdamW(grupos, lr=LR, betas=(0.9, 0.95))
        opt_tab = torch.optim.SparseAdam(tabelas, lr=LR,
                                         betas=(0.9, 0.95)) if tabelas else None
        ger = torch.Generator().manual_seed(seed + 100000)
        contagens = Counter()
        t0 = time.perf_counter()
        for _ in range(PASSOS):
            x, y = lote(modulos["treino"], 8, CTX, ger, ALFA, contagens)
            loss = F.cross_entropy(modelo(x).reshape(-1, VOCAB),
                                   y.reshape(-1))
            assert math.isfinite(loss.item()), f"loss nao finita {nome}"
            opt.zero_grad(set_to_none=True)
            if opt_tab:
                opt_tab.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(densos, 1.0)
            opt.step()
            if opt_tab:
                opt_tab.step()
            if modelo.tem_n:
                modelo.renormalizar()
        dt = time.perf_counter() - t0
        return {"condicao": nome, "seed": seed, "passos": PASSOS,
                "params": n_param,
                "loss_validacao": round(avaliar(modelo, val), 4),
                "tempo_s": round(dt, 2),
                "tempo_passo_ms": round(dt / PASSOS * 1000, 2)}

    def main():
        torch.set_num_threads(2)
        _, val, corpus, modulos = base.carregar_corpus()
        seed = int(os.environ.get("SEED", "1700"))
        grupo = os.environ.get("GRUPO", "A")
        assert seed in SEEDS, f"seed {seed} fora de 1700-1711"
        assert grupo in GRUPOS, f"grupo {grupo} fora de A/B"
        torch.manual_seed(seed)
        m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
        assert sum(p.numel() for p in m0.parameters()) == PARAMS_DENSO
        estado = copy.deepcopy(m0.state_dict())
        bracos = GRUPOS[grupo]
        rot = seed % len(bracos)
        ordem = bracos[rot:] + bracos[:rot]
        res = []
        for nome in ordem:
            try:
                r = treinar(nome, seed, val, modulos, estado)
                if grupo == "B" and nome == "denso":
                    r["condicao"] = "denso-ancora"
            except Exception as e:
                r = {"condicao": nome, "seed": seed,
                     "erro": f"{type(e).__name__}: {e}"}
            res.append(r)
            print(f"COND {r['condicao']} seed={seed} grupo={grupo} "
                  + (f"ERRO {r['erro']}" if "erro" in r else
                     f"loss={r['loss_validacao']} tempo={r['tempo_s']}"),
                  flush=True)
        Path("combo-memoria.json").write_text(json.dumps({
            "experimento": "COMBO-MEMORIA-FATORIAL", "seed": seed,
            "grupo": grupo, "ordem": ordem,
            "config": {"d": D, "camadas": CAMADAS, "cabecas": CABECAS,
                       "ctx": CTX, "batch": 8, "alfa": ALFA, "lr": LR,
                       "passos": PASSOS},
            "params_por_braco": {n: params_braco(n) for n in BRACOS},
            "corpus_hash": corpus["hash_global"], "resultados": res},
            indent=2))


if __name__ == "__main__":
    main()
