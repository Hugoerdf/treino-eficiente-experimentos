"""50M pilha EPN+AP6+MoE (preparado 2026-12-22).
Base EPN50-BPE (1,5881 vs denso 2,0097, 8/8) vs +AP6 vs +MoE top2
vs +AP6+MoE. Seeds 2000-2007.
RELANCAMENTO 2026-12-22: so bracos MoE/AP6MoE (base/AP6 ja obtidos;
MoE morreu no assert de params). Correcao: log_s_u MoE tem
510+4x295=1690 entradas vs ff=1693 (-3/camada x16 = -48); conta
pura corrigida, MoE = 50.968.769 (diff -16.368, -0,032%).
AP6: alfa -0,75 passos1-300, +0,10 301-600.
MoE: partilhado510+4x295 top2 cap1.5 aux0.01.
"""

import copy, json, math, os, time
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base
except ImportError:  # testes locais sem torch: so funcoes puras
    torch = nn = F = base = None

try:
    from bpe import (Codificador, ctx_iso_bytes, ic_unilateral95,
                     loss_por_byte, modulos_elegiveis, tamanhos_tokens)
except ImportError:  # local: testes inserem ../bpe-2026-12-20 no path
    Codificador = ctx_iso_bytes = ic_unilateral95 = None
    loss_por_byte = modulos_elegiveis = tamanhos_tokens = None

ALFA, LR, PASSOS, BATCH = 0.1, 1e-3, 600, 8
SEEDS = list(range(2000, 2008))
D, CAMADAS, CABECAS = 512, 16, 8
DH = D // CABECAS
VOCAB_BYTE, CTX_BYTE = 256, 128
VOCAB_BPE, CTX_BPE_ESPERADO = 1024, 50   # ctx real vem do manifesto
# braco -> (tipo, engram, ple, ngpt, ff)
# nome -> (tipo, engram, ple, ngpt, ff, ap6, moe)
BRACOS = {
    "EPN50":       ("bpe", 1, 1, 1, 1693, 0, 0),
    "EPN50-AP6":   ("bpe", 1, 1, 1, 1693, 1, 0),
    "EPN50-MoE":   ("bpe", 1, 1, 1, 1693, 0, 1),
    "EPN50-AP6MoE":("bpe", 1, 1, 1, 1693, 1, 1),
}
# Relancamento: so MoE/AP6MoE; EPN50/EPN50-AP6 ja obtidos na run
# anterior (mesmas seeds/init/dados, loss pareavel ao fundir resultados).
GRUPOS = {"A": ["EPN50-MoE"],
          "B": ["EPN50-AP6MoE"]}
E_EXP, H_SHARED, H_EXP = 4, 510, 295
CAP_FATOR, AUX_COEF = 1.5, 0.01
ORDENS, HASHES, ENTRADAS, DIM_TAB = (2, 3, 4), 2, 16384, 16
RECUP = len(ORDENS) * HASHES * DIM_TAB  # 96
PRIMO = 2147483647
SEMENTES_HASH = (0x9E3779B1, 0x85EBCA6B)
DIM_PLE = 128
ALFA_A0, ALFA_M0 = 0.25, 0.37
S_QK0, S_U0, S_Z0 = 8.0, math.sqrt(D), 10.0
GANHO_21M_BPE = -0.3930  # run 50982341482


def vocab_ctx(nome, ctx_bpe=CTX_BPE_ESPERADO):
    tipo = BRACOS[nome][0]
    return (VOCAB_BYTE, CTX_BYTE) if tipo == "byte" else (VOCAB_BPE, ctx_bpe)


def base_hash(vocab):
    """(base, pad) da codificacao n-grama; byte reproduz 258/257."""
    return vocab + 2, vocab + 1


def params_braco(nome, ctx_bpe=CTX_BPE_ESPERADO):
    """Conta pura (sem torch), conferida contra o modelo no treino."""
    _, e, p, n, ff, _ap6, moe = BRACOS[nome]
    vocab, ctx = vocab_ctx(nome, ctx_bpe)
    eng = 6 * ENTRADAS * DIM_TAB + (RECUP * D + D) + (D * RECUP + RECUP)
    ple = CAMADAS * (vocab * DIM_PLE + DIM_PLE * D + D + D * DIM_PLE + DIM_PLE)
    if n:
        corpo = (CAMADAS * (4 * D * D + 2 * D * ff) + (vocab + ctx) * D
                 + CAMADAS * 2 * D + CAMADAS * (ff + CABECAS) + 1)
    else:
        bloco = ((3 * D * D + 3 * D) + (D * D + D) + 2 * (2 * D)
                 + (D * ff + ff + ff * D + D))
        corpo = vocab * D + ctx * D + CAMADAS * bloco + 2 * D
    if moe:
        # MLP densa 2*D*ff -> partilhado+4exp (sem bias, nGPT) + router.
        # log_s_u tambem muda: ff -> H_SHARED + E_EXP*H_EXP (1693->1690,
        # -3/camada); omitir isto sobrecontava 48 (assert 2026-12-22).
        corpo += CAMADAS * (2 * D * (H_SHARED + E_EXP * H_EXP)
                            + D * E_EXP + E_EXP - 2 * D * ff
                            + (H_SHARED + E_EXP * H_EXP - ff))
    return corpo + (eng if e else 0) + (ple if p else 0)


def _diff(por, a, b):
    seeds = sorted(set(por.get(a, {})) & set(por.get(b, {})))
    ds = [por[a][s]["loss_byte"] - por[b][s]["loss_byte"] for s in seeds]
    if not ds:
        return {"n": 0, "seeds": [], "media": None, "vitorias": 0,
                "inf95": None, "sup95": None}
    media, inf, sup, _sd = ic_unilateral95(ds)
    return {"n": len(ds), "seeds": seeds, "media": round(media, 4),
            "vitorias": sum(1 for d in ds if d < 0),
            "inf95": round(inf, 4) if inf is not None else None,
            "sup95": round(sup, 4) if sup is not None else None,
            "por_seed": [round(d, 4) for d in ds]}


def _tempo_rel(por, a, b):
    seeds = sorted(set(por.get(a, {})) & set(por.get(b, {})))
    if not seeds:
        return None
    return round(sum(por[a][s]["tempo_passo_ms"] / por[b][s]["tempo_passo_ms"]
                     for s in seeds) / len(seeds), 3)


def _classificar(diff, tempo_rel):
    if diff["n"] < 6:
        return "insuficiente"
    vitorias_min = math.ceil(0.75 * diff["n"])
    tempo_ok = tempo_rel is not None and tempo_rel <= 1.15
    if (diff["media"] <= -0.02 and diff["sup95"] < 0
            and diff["vitorias"] >= vitorias_min and tempo_ok):
        return "avanca_forte"
    if (diff["media"] <= -0.01 and diff["sup95"] < 0.01
            and diff["vitorias"] >= vitorias_min and tempo_ok):
        return "avanca"
    if diff["inf95"] is not None and diff["inf95"] >= -0.01:
        return "morre"
    return "inconclusivo"


def analisar(resultados):
    por = {}
    for r in resultados:
        if "erro" not in r:
            por.setdefault(r["condicao"], {})[r["seed"]] = r
    medias = {n: round(sum(r["loss_byte"] for r in por[n].values())
                       / len(por[n]), 4) for n in por}
    saida = {"medias_loss_byte": medias,
             "n_por_braco": {n: len(por.get(n, {})) for n in BRACOS}}
    for nome in ["EPN50-AP6", "EPN50-MoE", "EPN50-AP6MoE"]:
        d = _diff(por, nome, "EPN50")
        t = _tempo_rel(por, nome, "EPN50")
        saida[nome + "_vs_EPN50"] = {**d, "tempo_relativo": t,
                                     "veredito": _classificar(d, t)}
    # interacao AP6 x MoE: combo - AP6 - MoE + base (por seed)
    seeds = sorted(set.intersection(*[set(por.get(n, {})) for n in BRACOS])) \
        if all(por.get(n) for n in BRACOS) else []
    if seeds:
        inter = [por["EPN50-AP6MoE"][s]["loss_byte"] - por["EPN50-AP6"][s]["loss_byte"]
                 - por["EPN50-MoE"][s]["loss_byte"] + por["EPN50"][s]["loss_byte"]
                 for s in seeds]
        saida["interacao_ap6_moe"] = {"n": len(seeds),
                                      "media": round(sum(inter) / len(inter), 4)}
    return saida


if torch is not None:
    def norm(x):
        return F.normalize(x, dim=-1)

    def ids_hash(x, vocab):
        base_cod, pad = base_hash(vocab)
        B, T = x.shape
        xp = F.pad(x + 1, (3, 0), value=pad)
        cols = []
        for n in ORDENS:
            c = torch.zeros(B, T, dtype=torch.int64)
            for i in range(n):
                c = (c * base_cod + xp[:, 3 - i:3 - i + T]) % PRIMO
            for s in SEMENTES_HASH:
                h = ((c ^ s) * 2654435761) % PRIMO
                cols.append((h >> 8) % ENTRADAS)
        return torch.stack(cols, dim=-1)

    class Engram(nn.Module):
        def __init__(self, vocab):
            super().__init__()
            self.vocab = vocab
            self.tabelas = nn.ModuleList(
                nn.Embedding(ENTRADAS, DIM_TAB, sparse=True)
                for _ in range(len(ORDENS) * HASHES))
            self.proj = nn.Linear(RECUP, D)
            self.gate = nn.Linear(D, RECUP)
            for t in self.tabelas:
                nn.init.normal_(t.weight, std=0.02)

        def forward(self, h, x):
            ids = ids_hash(x, self.vocab)
            rec = torch.cat([self.tabelas[i](ids[..., i])
                             for i in range(len(self.tabelas))], dim=-1)
            return self.proj(torch.sigmoid(self.gate(h)) * rec)

    class PLE(nn.Module):
        def __init__(self, vocab):
            super().__init__()
            self.tabelas = nn.ModuleList(
                nn.Embedding(vocab, DIM_PLE) for _ in range(CAMADAS))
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
        def __init__(self, ff, moe=False):
            super().__init__()
            self.moe = moe
            self.wq = nn.Parameter(torch.empty(D, D))
            self.wk = nn.Parameter(torch.empty(D, D))
            self.wv = nn.Parameter(torch.empty(D, D))
            self.wo = nn.Parameter(torch.empty(D, D))
            if moe:
                self.router = nn.Linear(D, E_EXP)
                self.wu_s = nn.Parameter(torch.empty(H_SHARED, D))
                self.wd_s = nn.Parameter(torch.empty(D, H_SHARED))
                self.wu_e = nn.Parameter(torch.empty(E_EXP, H_EXP, D))
                self.wd_e = nn.Parameter(torch.empty(E_EXP, D, H_EXP))
                self.wu = self.wd = None
                ff = H_SHARED
            else:
                self.wu = nn.Parameter(torch.empty(ff, D))
                self.wd = nn.Parameter(torch.empty(D, ff))
            self.a_a = nn.Parameter(torch.zeros(D))
            self.a_m = nn.Parameter(torch.zeros(D))
            self.log_s_qk = nn.Parameter(
                torch.full((CABECAS,), math.log(S_QK0)))
            self.log_s_u = nn.Parameter(
                torch.full((ff,), math.log(S_U0)))
            if moe:
                self.log_s_u_e = nn.Parameter(
                    torch.full((E_EXP, H_EXP), math.log(S_U0)))

        def matrizes(self):
            base = [self.wq, self.wk, self.wv, self.wo]
            if self.moe:
                return base + [self.wu_s, self.wd_s] + \
                    [self.wu_e[i] for i in range(E_EXP)] + \
                    [self.wd_e[i] for i in range(E_EXP)]
            return base + [self.wu, self.wd]

        def mlp_moe(self, h):
            # top2 agrupado capacidade 1.5x, overflow omitido registado
            B, T, _ = h.shape; N = B * T; xf = h.reshape(N, D)
            probs = F.softmax(self.router(xf), dim=-1)
            topv, topi = probs.topk(2, dim=-1)
            pesos = topv / topv.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                frac = F.one_hot(topi, E_EXP).float().sum(1).mean(0) / 2
            aux = E_EXP * (frac.detach() * probs.mean(0)).sum()
            tok = torch.arange(N).repeat_interleave(2)
            esp, w = topi.reshape(-1), pesos.reshape(-1)
            ordem = torch.argsort(esp, stable=True)
            esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
            cont = torch.bincount(esp_s, minlength=E_EXP)
            ini = torch.cat([torch.zeros(1, dtype=torch.long), cont.cumsum(0)[:-1]])
            pos = torch.arange(N * 2) - ini[esp_s]
            cap = math.ceil(CAP_FATOR * 2 * N / E_EXP)
            dentro = pos < cap
            agrupado = xf.new_zeros(E_EXP, cap, D)
            agrupado[esp_s[dentro], pos[dentro]] = xf[tok_s[dentro]]
            hh = F.gelu(torch.bmm(agrupado, self.wu_e.transpose(1, 2))
                        * self.log_s_u_e.exp().view(E_EXP, 1, H_EXP))
            y = torch.bmm(hh, self.wd_e.transpose(1, 2))
            saida = xf.new_zeros(N, D)
            saida.index_add_(0, tok_s[dentro],
                             y[esp_s[dentro], pos[dentro]] * w_s[dentro].unsqueeze(1))
            u = F.gelu((xf @ self.wu_s.t()) * self.log_s_u.exp())
            saida = saida + u @ self.wd_s.t()
            with torch.no_grad():
                self.stats = {"utilizacao": [round(v, 4) for v in frac.tolist()],
                              "overflow": round(float(1 - dentro.float().mean()), 4)}
            return saida.reshape(B, T, D), AUX_COEF * aux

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
            if self.moe:
                saida, aux = self.mlp_moe(h)
                h_m = norm(saida)
            else:
                u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
                h_m = norm(u @ self.wd.t()); aux = 0.0
            return norm(h + (ALFA_M0 * self.a_m.exp()) * (h_m - h)), aux

    class Modelo(nn.Module):
        def __init__(self, nome, seed, ctx_bpe):
            super().__init__()
            self.nome = nome
            _, self.tem_e, self.tem_p, self.tem_n, ff, self.ap6, self.moe = BRACOS[nome]
            self.ff = ff
            self.vocab, self.ctx = vocab_ctx(nome, ctx_bpe)
            if self.tem_n:
                self.emb = nn.Parameter(torch.empty(self.vocab, D))
                self.pos = nn.Parameter(torch.empty(self.ctx, D))
                self.blocos = nn.ModuleList(
                    BlocoNGPT(ff, moe=bool(self.moe)) for _ in range(CAMADAS))
                self.log_s_z = nn.Parameter(torch.tensor(math.log(S_Z0)))
            else:
                self.emb = nn.Embedding(self.vocab, D)
                self.pos = nn.Embedding(self.ctx, D)
                self.blocos = nn.ModuleList(
                    BlocoPadrao(ff) for _ in range(CAMADAS))
                self.ln_f = nn.LayerNorm(D)
                self.saida = nn.Linear(D, self.vocab, bias=False)
                self.saida.weight = self.emb.weight
            if self.tem_e:
                torch.manual_seed(seed + 777)
                self.engram = Engram(self.vocab)
            if self.tem_p:
                torch.manual_seed(seed + 888)
                self.ple = PLE(self.vocab)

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
            """Init emparelhada do denso ff=1536 do mesmo vocab."""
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
                        if bloco.moe:
                            wu = estado[p + "mlp.0.weight"]; wd = estado[p + "mlp.2.weight"]
                            bloco.wu_s.copy_(wu[:H_SHARED]); bloco.wd_s.copy_(wd[:, :H_SHARED])
                            for e in range(E_EXP):
                                ini = H_SHARED + e * H_EXP
                                bloco.wu_e[e].copy_(wu[ini:ini + H_EXP])
                                bloco.wd_e[e].copy_(wd[:, ini:ini + H_EXP])
                            torch.manual_seed(555)
                            with torch.no_grad():
                                nn.init.normal_(bloco.router.weight, std=0.02)
                                nn.init.zeros_(bloco.router.bias)
                        else:
                            bloco.wu.copy_(estado[p + "mlp.0.weight"][:self.ff])
                            bloco.wd.copy_(estado[p + "mlp.2.weight"][:, :self.ff])
                    self.renormalizar()
                else:
                    proprio = self.state_dict()
                    for nome_t, tensor in estado.items():
                        if nome_t not in proprio:
                            continue
                        alvo = proprio[nome_t]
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
            aux_total = 0.0
            for i, bloco in enumerate(self.blocos):
                h, aux = bloco(h, mascara)
                aux_total = aux_total + aux
                if i == 1 and self.tem_e:
                    h = self._somar_memoria(h, self.engram(h, x))
                if self.tem_p:
                    h = self._somar_memoria(h, self.ple(h, x, i))
            logits = self.log_s_z.exp() * (h @ self.emb.t())
            return logits, aux_total / CAMADAS

    def janelas_val(toks_val, ctx):
        """Janelas nao sobrepostas por modulo (protocolo bpe.py)."""
        janelas = []
        for m in sorted(toks_val):
            dados = toks_val[m]
            for ini in range(0, len(dados) - ctx - 1, ctx):
                janelas.append((dados[ini:ini + ctx],
                                dados[ini + 1:ini + ctx + 1]))
        return janelas

    @torch.no_grad()
    def avaliar(modelo, janelas, tam):
        """Loss nats/byte em batch 32; fora do relogio de treino."""
        modelo.eval()
        soma, bytes_alvo = 0.0, 0
        for i in range(0, len(janelas), 32):
            lote_j = janelas[i:i + 32]
            x = torch.tensor([j[0] for j in lote_j])
            y = torch.tensor([j[1] for j in lote_j])
            soma += F.cross_entropy(modelo(x)[0].reshape(-1, modelo.vocab),
                                    y.reshape(-1), reduction="sum").item()
            bytes_alvo += sum(tam[t] for j in lote_j for t in j[1])
        modelo.train()
        return loss_por_byte(soma, bytes_alvo), bytes_alvo

    def treinar(nome, seed, ctx_bpe, dados_tipo, estado):
        modelo = Modelo(nome, seed, ctx_bpe)
        modelo.carregar_backbone(estado)
        n_param = sum(p.numel() for p in modelo.parameters())
        assert n_param == params_braco(nome, ctx_bpe), \
            f"{nome}: {n_param} != {params_braco(nome, ctx_bpe)}"
        tabelas = list(modelo.engram.tabelas.parameters()) \
            if modelo.tem_e else []
        ids_tab = {id(p) for p in tabelas}
        densos = [p for p in modelo.parameters()
                  if id(p) not in ids_tab and p.requires_grad]
        if modelo.tem_n:  # receita nGPT: sem weight decay (declarado)
            grupos = [{"params": densos, "weight_decay": 0.0}]
        else:
            grupos = [{"params": [p for p in densos if p.dim() >= 2],
                       "weight_decay": 0.1},
                      {"params": [p for p in densos if p.dim() < 2],
                       "weight_decay": 0.0}]
        opt = torch.optim.AdamW(grupos, lr=LR, betas=(0.9, 0.95))
        opt_tab = torch.optim.SparseAdam(tabelas, lr=LR,
                                         betas=(0.9, 0.95)) if tabelas else None
        toks, nomes = dados_tipo["toks_treino"], dados_tipo["nomes"]
        probs = dados_tipo["probs_ap6"] if modelo.ap6 else dados_tipo["probs"]
        ctx = modelo.ctx
        ger = torch.Generator().manual_seed(seed + 100000)
        t0 = time.perf_counter()  # so loop de treino (amostragem incl.)
        for passo in range(PASSOS):
            p_passo = probs[0] if (modelo.ap6 and passo < 300) else (probs[1] if modelo.ap6 else probs)
            esc = torch.multinomial(p_passo, BATCH, replacement=True,
                                    generator=ger)
            xs, ys = [], []
            for i in esc.tolist():
                dados = toks[nomes[i]]
                j = int(torch.randint(len(dados) - ctx - 1, (1,),
                                      generator=ger))
                xs.append(dados[j:j + ctx]); ys.append(dados[j + 1:j + ctx + 1])
            x, y = torch.tensor(xs), torch.tensor(ys)
            logits, aux = modelo(x)
            loss = F.cross_entropy(logits.reshape(-1, modelo.vocab),
                                   y.reshape(-1)) + aux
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
        loss_byte, bytes_alvo = avaliar(modelo, dados_tipo["janelas_val"],
                                        dados_tipo["tam"])
        return {"condicao": nome, "seed": seed, "passos": PASSOS,
                "vocab": modelo.vocab, "ctx": ctx, "params": n_param,
                "loss_byte": round(loss_byte, 4),
                "bytes_alvo_val": bytes_alvo,
                "tempo_treino_s": round(dt, 2),
                "tempo_passo_ms": round(dt / PASSOS * 1000, 2)}

    def _dados_tipo(tipo, bytes_mod, cod, merges, ctx):
        vocab = VOCAB_BYTE if tipo == "byte" else VOCAB_BPE
        tam = tamanhos_tokens(merges, vocab)
        toks_todos = {c: {m: (cod.codificar(b) if cod else list(b))
                          for m, b in d.items() if len(b) > 200}
                      for c, d in bytes_mod.items()}
        toks = {c: modulos_elegiveis(d, ctx) for c, d in toks_todos.items()}
        excluidos = {c: len(toks_todos[c]) - len(toks[c]) for c in toks}
        assert toks["treino"] and toks["validacao"], \
            f"{tipo}: sem modulos elegiveis ctx={ctx} excluidos={excluidos}"
        nomes = sorted(toks["treino"])
        tamanhos = [len(bytes_mod["treino"][m]) for m in nomes]
        pesos = torch.tensor([t ** ALFA for t in tamanhos], dtype=torch.double)
        probs_ap6 = []
        for alfa in (-0.75, 0.10):
            w = torch.tensor([t ** alfa for t in tamanhos], dtype=torch.double)
            probs_ap6.append(w / w.sum())
        return {"toks_treino": toks["treino"], "nomes": nomes,
                "probs": pesos / pesos.sum(), "probs_ap6": probs_ap6, "tam": tam,
                "janelas_val": janelas_val(toks["validacao"], ctx),
                "excluidos": excluidos}

    def main():
        torch.set_num_threads(2)
        seed = int(os.environ.get("SEED", "2000"))
        assert seed in SEEDS, f"seed {seed} fora de 2000-2007"
        manifesto = json.loads(Path("bpe-manifesto.json").read_text())
        merges = [tuple(p) for p in manifesto["merges"]]
        ctx_bpe = manifesto["vocabs"][str(VOCAB_BPE)]["ctx_iso_bytes"]
        bpt = manifesto["vocabs"][str(VOCAB_BPE)]["bytes_por_token_treino"]
        assert ctx_bpe == ctx_iso_bytes(bpt) and ctx_bpe <= CTX_BYTE
        _, _, corpus, modulos = base.carregar_corpus()
        assert corpus["hash_global"] == manifesto["corpus_hash"]
        bytes_mod = {c: {m: bytes(t.tolist()) for m, t in d.items()}
                     for c, d in modulos.items()}
        t_tok = time.perf_counter()
        dados = {"bpe": _dados_tipo("bpe", bytes_mod,
                                    Codificador(merges, VOCAB_BPE),
                                    merges, ctx_bpe)}
        tempo_tokenizacao = round(time.perf_counter() - t_tok, 2)
        torch.manual_seed(seed)
        m0_bpe = base.Transformer(D, CAMADAS, CABECAS, ctx_bpe, vocab=VOCAB_BPE)
        assert sum(p.numel() for p in m0_bpe.parameters()) == 50989056
        estados = {"bpe": copy.deepcopy(m0_bpe.state_dict())}
        grupo = os.environ.get("GRUPO", "A")
        assert grupo in GRUPOS, grupo
        bracos = GRUPOS[grupo]
        rot = seed % len(bracos)
        ordem = bracos[rot:] + bracos[:rot]
        res = []
        for nome in ordem:
            try:
                r = treinar(nome, seed, ctx_bpe,
                            dados[BRACOS[nome][0]], estados[BRACOS[nome][0]])
            except Exception as e:  # erro num braco nao mata os outros
                r = {"condicao": nome, "seed": seed,
                     "erro": f"{type(e).__name__}: {e}"}
            res.append(r)
            print(f"COND {nome} seed={seed} "
                  + (f"ERRO {r['erro']}" if "erro" in r else
                     f"loss_byte={r['loss_byte']} "
                     f"tempo_treino={r['tempo_treino_s']}"), flush=True)
        Path("modelo50m-pilha.json").write_text(json.dumps({
            "experimento": "MODELO50M-PILHA-EPN-AP6-MOE", "seed": seed, "grupo": grupo, "ordem": ordem,
            "config": {"d": D, "camadas": CAMADAS, "cabecas": CABECAS,
                       "batch": BATCH, "alfa": ALFA, "lr": LR,
                       "passos": PASSOS, "vocab_bpe": VOCAB_BPE,
                       "ctx_bpe": ctx_bpe, "bytes_por_token_treino": bpt},
            "params_por_braco": {n: params_braco(n, ctx_bpe) for n in BRACOS},
            "manifesto_hash": manifesto["hash"],
            "corpus_hash": corpus["hash_global"],
            "tempo_tokenizacao_s": tempo_tokenizacao,
            "excluidos": {t: dados[t]["excluidos"] for t in dados},
            "resultados": res}, indent=2))


if __name__ == "__main__":
    main()
