"""Combo EPN com BPE limpo (preparado 2026-12-22, NAO lancado).

Pergunta: quanto do ganho byte-level do combo Engram+PLE+nGPT
(run 50917886585, seeds 1700-1711, EPN-denso = -0,7909 nats/byte,
12/12, tempo 1,018x) sobrevive quando a tokenizacao passa a BPE?
Engram/PLE exploram estatistica local de bytes e o BPE entrega
parte dessa ortografia dentro do token: interacao negativa e o
risco central. Nao somar ganhos no papel; medir emparelhado.

Bracos (todos no MESMO job por seed, ordem rodada):
  denso-byte  vocab256  ctx128 ff1536          (ancora byte)
  EPN-byte    vocab256  ctx128 ff1190          (replica combo)
  denso-bpe   vocab1024 ctx~50 ff1536          (controlo BPE)
  EN-bpe      vocab1024 ctx~50 ff1361          (sem PLE)
  EPN-bpe     vocab1024 ctx~50 ff1062          (combo BPE)
EN-bpe entra porque foi o par sinergico (-0,2360) e a PLE e a peca
mais ameacada pelo BPE (tabela por token, vocab maior): EPN-bpe vs
EN-bpe isola o valor da PLE sob BPE. E isolado nao entra: se EN-bpe
morrer, nao se distingue E de N (limite declarado, follow-up).

Vocab 1024 (nao 4096): tabela PLE = 12 camadas x V x 128. Extra vs
byte: 1024:+1,18M (ff -128), 2048:+2,75M (ff -298), 4096:+5,90M
(ff -639 -> ff~551, corpo esmagado, confound). A 1024 os mecanismos
ficam identicos aos byte (DIM_PLE=128, tabelas Engram iguais, nGPT
igual) e so a tokenizacao muda. Limite: 1024 pode nao ser o vocab
otimo; 4096 exige redesenho PLE (partilhada/low-dim) como variavel
separada. BPE anterior (4/12 seeds, gate incompleto) nao elegeu
vocab, logo nao ha cherry-picking de vencedor.

Iso-bytes: ctx_bpe = round(128/bytes_por_token_treino) do manifesto
selado (esperado 50, bpt~2,559), batch 8, 600 passos, alfa 0,1,
lr 1e-3: mesmos bytes/passo (~1024), menos posicoes (400 vs 1024).
Iso-params aprox por vocab (memoria paga com FFN): diffs vs denso
do mesmo vocab <=0,006% (ver params_braco/testes).
Metrica: loss validacao nats/BYTE, avaliacao deterministica janelas
nao sobrepostas por modulo, batch 32, FORA do relogio de treino
(correcao da auditoria BPE n=4: tempo contaminado por avaliacao
batch=1). Mesma avaliacao byte e BPE => razao de sobrevivencia
ganho_bpe/ganho_byte emparelhada nas mesmas seeds novas 1800-1811.

Adaptacoes vs combo_memoria.py (copia adaptada, nao import: os
globais VOCAB/CTX/BRACOS dele sao byte-fixos e o treino/avaliacao
usam lotes byte de alfa_confirm):
  1. vocab/ctx parametrizados por braco; PLE tabela V x 128.
  2. Hash Engram: base=V+2, pad=V+1 (byte: 258/257, identico ao
     original). Com base 258 e tokens ate 1023 a codificacao do
     n-grama deixava de ser injetiva antes do hash.
  3. Amostragem/avaliacao sobre listas de tokens (logica de bpe.py:
     pesos bytes^alfa, modulos elegiveis len>ctx+1, loss/byte).
  4. Init emparelhada byte->BPE: blocos identicos, emb[0:256] e
     pos[0:ctx] copiadas do denso-byte da seed; emb[256:] normal
     seed+555. Dentro de cada vocab, backbone fatiado como no combo.
Dependencias no repo publico (lab/): exp0003.py (corpus/Transformer),
bpe.py (tokenizador/manifesto/ic). alfa_confirm/combo_memoria NAO
sao importados. Erro num braco fica registado e nao mata os outros.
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
SEEDS = list(range(1800, 1812))          # novas, nao usadas
D, CAMADAS, CABECAS = 384, 12, 6
DH = D // CABECAS
VOCAB_BYTE, CTX_BYTE = 256, 128
VOCAB_BPE, CTX_BPE_ESPERADO = 1024, 50   # ctx real vem do manifesto
# braco -> (tipo, engram, ple, ngpt, ff)
BRACOS = {
    "denso-byte": ("byte", 0, 0, 0, 1536),
    "EPN-byte":   ("byte", 1, 1, 1, 1190),
    "denso-bpe":  ("bpe", 0, 0, 0, 1536),
    "EN-bpe":     ("bpe", 1, 0, 1, 1361),
    "EPN-bpe":    ("bpe", 1, 1, 1, 1062),
}
ORDENS, HASHES, ENTRADAS, DIM_TAB = (2, 3, 4), 2, 16384, 16
RECUP = len(ORDENS) * HASHES * DIM_TAB  # 96
PRIMO = 2147483647
SEMENTES_HASH = (0x9E3779B1, 0x85EBCA6B)
DIM_PLE = 128
ALFA_A0, ALFA_M0 = 0.25, 0.37
S_QK0, S_U0, S_Z0 = 8.0, math.sqrt(D), 10.0
GANHO_BYTE_HISTORICO = -0.7909  # run 50917886585, so referencia


def vocab_ctx(nome, ctx_bpe=CTX_BPE_ESPERADO):
    tipo = BRACOS[nome][0]
    return (VOCAB_BYTE, CTX_BYTE) if tipo == "byte" else (VOCAB_BPE, ctx_bpe)


def base_hash(vocab):
    """(base, pad) da codificacao n-grama; byte reproduz 258/257."""
    return vocab + 2, vocab + 1


def params_braco(nome, ctx_bpe=CTX_BPE_ESPERADO):
    """Conta pura (sem torch), conferida contra o modelo no treino."""
    _, e, p, n, ff = BRACOS[nome]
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
    """Tiers pre-registrados do ganho (diff negativo = melhor)."""
    if diff["n"] < 8:
        return "insuficiente"
    vitorias_min = math.ceil(0.75 * diff["n"])
    tempo_ok = tempo_rel is not None and tempo_rel <= 1.15
    if (diff["media"] <= -0.20 and diff["sup95"] <= -0.05
            and diff["vitorias"] >= vitorias_min and tempo_ok):
        return "sobrevive_forte"   # >=~25% do ganho byte historico
    if (diff["media"] <= -0.05 and diff["sup95"] < 0
            and diff["vitorias"] >= vitorias_min and tempo_ok):
        return "sobrevive"
    if diff["inf95"] is not None and diff["inf95"] >= -0.01:
        return "morre"             # ganho <0,01 com confianca 95%
    return "inconclusivo"


def analisar(resultados):
    """Gates mecanizados. resultados: dicts condicao/seed/loss_byte/
    tempo_passo_ms (erro registado em 'erro', ignorado nas contas)."""
    por = {}
    for r in resultados:
        if "erro" not in r:
            por.setdefault(r["condicao"], {})[r["seed"]] = r
    epn_bpe = _diff(por, "EPN-bpe", "denso-bpe")       # primario
    en_bpe = _diff(por, "EN-bpe", "denso-bpe")         # secundario
    epn_byte = _diff(por, "EPN-byte", "denso-byte")    # ancora/replica
    ple_bpe = _diff(por, "EPN-bpe", "EN-bpe")          # valor da PLE
    tempos = {n: _tempo_rel(por, n, "denso-bpe")
              for n in ("EN-bpe", "EPN-bpe")}
    tempos["EPN-byte_vs_denso-byte"] = _tempo_rel(por, "EPN-byte", "denso-byte")
    # sobrevivencia emparelhada: mesmas seeds nos 4 bracos da razao
    seeds_r = sorted(set(por.get("EPN-bpe", {})) & set(por.get("denso-bpe", {}))
                     & set(por.get("EPN-byte", {})) & set(por.get("denso-byte", {})))
    sobrevivencia = {"n": len(seeds_r), "razao_medias": None,
                     "razao_mediana_seed": None, "instavel": True}
    if seeds_r:
        g_bpe = [por["EPN-bpe"][s]["loss_byte"] - por["denso-bpe"][s]["loss_byte"]
                 for s in seeds_r]
        g_byte = [por["EPN-byte"][s]["loss_byte"] - por["denso-byte"][s]["loss_byte"]
                  for s in seeds_r]
        media_byte = sum(g_byte) / len(g_byte)
        razoes = sorted(a / b for a, b in zip(g_bpe, g_byte) if b < -0.05)
        sobrevivencia.update(
            ganho_bpe_medio=round(sum(g_bpe) / len(g_bpe), 4),
            ganho_byte_medio=round(media_byte, 4),
            razao_medias=round((sum(g_bpe) / len(g_bpe)) / media_byte, 3)
            if media_byte < -0.05 else None,
            razao_mediana_seed=round(razoes[len(razoes) // 2], 3)
            if razoes else None,
            instavel=media_byte >= -0.05)
    vitorias_min = math.ceil(0.75 * ple_bpe["n"]) if ple_bpe["n"] else 99
    if ple_bpe["n"] >= 8 and ple_bpe["media"] <= -0.01 \
            and ple_bpe["vitorias"] >= vitorias_min:
        ple_veredito = "ple_mantem_valor_bpe"
    elif ple_bpe["n"] >= 8 and ple_bpe["inf95"] is not None \
            and ple_bpe["inf95"] >= -0.01:
        ple_veredito = "ple_sem_valor_bpe"
    elif ple_bpe["n"] < 8:
        ple_veredito = "insuficiente"
    else:
        ple_veredito = "inconclusivo"
    medias = {n: round(sum(r["loss_byte"] for r in por[n].values())
                       / len(por[n]), 4) for n in por}
    return {"medias_loss_byte": medias,
            "n_por_braco": {n: len(por.get(n, {})) for n in BRACOS},
            "EPN_bpe_vs_denso_bpe": epn_bpe,
            "EN_bpe_vs_denso_bpe": en_bpe,
            "EPN_byte_vs_denso_byte": epn_byte,
            "EPN_bpe_vs_EN_bpe_ple": ple_bpe,
            "tempo_relativo": tempos,
            "veredito_EPN_bpe": _classificar(epn_bpe, tempos["EPN-bpe"]),
            "veredito_EN_bpe": _classificar(en_bpe, tempos["EN-bpe"]),
            "veredito_PLE_bpe": ple_veredito,
            "sobrevivencia": sobrevivencia,
            "ganho_byte_historico_ref": GANHO_BYTE_HISTORICO}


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
        def __init__(self, nome, seed, ctx_bpe):
            super().__init__()
            self.nome = nome
            _, self.tem_e, self.tem_p, self.tem_n, ff = BRACOS[nome]
            self.ff = ff
            self.vocab, self.ctx = vocab_ctx(nome, ctx_bpe)
            if self.tem_n:
                self.emb = nn.Parameter(torch.empty(self.vocab, D))
                self.pos = nn.Parameter(torch.empty(self.ctx, D))
                self.blocos = nn.ModuleList(
                    BlocoNGPT(ff) for _ in range(CAMADAS))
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
            for i, bloco in enumerate(self.blocos):
                h = bloco(h, mascara)
                if i == 1 and self.tem_e:
                    h = self._somar_memoria(h, self.engram(h, x))
                if self.tem_p:
                    h = self._somar_memoria(h, self.ple(h, x, i))
            if self.tem_n:
                return self.log_s_z.exp() * (h @ self.emb.t())
            return self.saida(self.ln_f(h))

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
            soma += F.cross_entropy(modelo(x).reshape(-1, modelo.vocab),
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
        toks, nomes, probs = dados_tipo["toks_treino"], dados_tipo["nomes"], \
            dados_tipo["probs"]
        ctx = modelo.ctx
        ger = torch.Generator().manual_seed(seed + 100000)
        t0 = time.perf_counter()  # so loop de treino (amostragem incl.)
        for _ in range(PASSOS):
            esc = torch.multinomial(probs, BATCH, replacement=True,
                                    generator=ger)
            xs, ys = [], []
            for i in esc.tolist():
                dados = toks[nomes[i]]
                j = int(torch.randint(len(dados) - ctx - 1, (1,),
                                      generator=ger))
                xs.append(dados[j:j + ctx]); ys.append(dados[j + 1:j + ctx + 1])
            x, y = torch.tensor(xs), torch.tensor(ys)
            loss = F.cross_entropy(modelo(x).reshape(-1, modelo.vocab),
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
        pesos = torch.tensor([len(bytes_mod["treino"][m]) ** ALFA
                              for m in nomes], dtype=torch.double)
        return {"toks_treino": toks["treino"], "nomes": nomes,
                "probs": pesos / pesos.sum(), "tam": tam,
                "janelas_val": janelas_val(toks["validacao"], ctx),
                "excluidos": excluidos}

    def main():
        torch.set_num_threads(2)
        seed = int(os.environ.get("SEED", "1800"))
        assert seed in SEEDS, f"seed {seed} fora de 1800-1811"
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
        dados = {"byte": _dados_tipo("byte", bytes_mod, None, merges, CTX_BYTE),
                 "bpe": _dados_tipo("bpe", bytes_mod,
                                    Codificador(merges, VOCAB_BPE),
                                    merges, ctx_bpe)}
        tempo_tokenizacao = round(time.perf_counter() - t_tok, 2)
        # init emparelhada: denso-byte da seed -> denso-bpe (blocos,
        # emb[0:256], pos[0:ctx] copiados; emb[256:] seed+555)
        torch.manual_seed(seed)
        m0_byte = base.Transformer(D, CAMADAS, CABECAS, CTX_BYTE, vocab=VOCAB_BYTE)
        assert sum(p.numel() for p in m0_byte.parameters()) == \
            params_braco("denso-byte", ctx_bpe)
        estado_byte = copy.deepcopy(m0_byte.state_dict())
        m0_bpe = base.Transformer(D, CAMADAS, CABECAS, ctx_bpe, vocab=VOCAB_BPE)
        assert sum(p.numel() for p in m0_bpe.parameters()) == \
            params_braco("denso-bpe", ctx_bpe)
        with torch.no_grad():
            for k, v in m0_bpe.state_dict().items():
                if k in estado_byte and v.shape == estado_byte[k].shape:
                    v.copy_(estado_byte[k])
            g = torch.Generator().manual_seed(seed + 555)
            m0_bpe.emb.weight[256:].normal_(0, 0.02, generator=g)
            m0_bpe.emb.weight[:256].copy_(estado_byte["emb.weight"])
            m0_bpe.pos.weight.copy_(estado_byte["pos.weight"][:ctx_bpe])
        estados = {"byte": estado_byte,
                   "bpe": copy.deepcopy(m0_bpe.state_dict())}
        bracos = list(BRACOS)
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
        Path("combo-bpe.json").write_text(json.dumps({
            "experimento": "COMBO-EPN-BPE1024", "seed": seed, "ordem": ordem,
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
