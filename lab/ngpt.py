"""nGPT-Lite screening (preparado 2026-12-20, nao lancado). Ver FREEZE.md.
Transformer normalizado na hiperesfera (Loshchilov et al. 2024), versao
Lite auditavel sobre o corpo de referencia d=384, 12 camadas, 6 cabecas,
ctx128, byte-level 256:
- vetores ocultos unitarios; atualizacao residual e interpolacao
  h <- Norm(h + alfa * (h_sub - h)), alfa_A0=0,25, alfa_M0=0,37;
- linhas de todas as matrizes (emb, pos, Q/K/V/O, MLP up/down)
  renormalizadas apos cada passo do otimizador;
- sem LayerNorm, sem biases, sem weight decay, sem warmup nos bracos
  nGPT (receita do artigo); atencao por cosseno com escala s_qk,
  MLP GELU com escala s_u por unidade, logits s_z * cosseno.
Bracos: controlo (base intacta), ngpt-fixo (alfa/escalas constantes,
requires_grad=False), ngpt-elr (eigen learning rates alfa por dimensao
e escalas aprendiveis em log). SEM Muon: AdamW lr 1e-3 constante
betas 0,9/0,95 clip 1,0 nos tres bracos; controlo wd 0,1/0 como sempre.
Init emparelhada: matrizes nGPT sao as do controlo com linhas
normalizadas (mesmas direcoes iniciais); mesmos lotes por seed.
Seeds 1500-1511, 600 passos, alfa amostragem 0,1.
Params: controlo 21.441.792; nGPT 21.408.841 (-32.951, -0,154%:
saem LN+biases, entram alfa/escalas; conta em FREEZE.md)."""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import exp0003 as base
from alfa_confirm import lote

PARAMS_CONTROLO = 21_441_792
PARAMS_NGPT = 21_408_841
ALFA_AMOSTRA, LR, PASSOS = 0.1, 1e-3, 600
SEEDS = list(range(1500, 1512))
BRACOS = ["controlo", "ngpt-fixo", "ngpt-elr"]
D, CAMADAS, CABECAS, CTX, VOCAB = 384, 12, 6, 128, 256
DH = D // CABECAS
ALFA_A0, ALFA_M0 = 0.25, 0.37          # eigen LR iniciais (artigo ~0,25/0,37)
S_QK0 = math.sqrt(DH)                  # 8: cosseno -> logits de atencao
S_U0 = math.sqrt(D)                    # pre-ativacao GELU com desvio ~1
S_Z0 = 10.0                            # cosseno -> logits de saida


def params_ngpt():
    matrizes = CAMADAS * (4 * D * D + 2 * D * 4 * D)
    emb_pos = (VOCAB + CTX) * D
    alfa = CAMADAS * 2 * D
    escalas = CAMADAS * (4 * D + CABECAS) + 1
    return matrizes + emb_pos + alfa + escalas


def norm(x):
    return F.normalize(x, dim=-1)


class BlocoNGPT(nn.Module):
    def __init__(self, aprendivel):
        super().__init__()
        self.wq = nn.Parameter(torch.empty(D, D))
        self.wk = nn.Parameter(torch.empty(D, D))
        self.wv = nn.Parameter(torch.empty(D, D))
        self.wo = nn.Parameter(torch.empty(D, D))
        self.wu = nn.Parameter(torch.empty(4 * D, D))
        self.wd = nn.Parameter(torch.empty(D, 4 * D))
        # eigen learning rates por dimensao: alfa = alfa0 * exp(a), a0=0
        self.a_a = nn.Parameter(torch.zeros(D), requires_grad=aprendivel)
        self.a_m = nn.Parameter(torch.zeros(D), requires_grad=aprendivel)
        self.log_s_qk = nn.Parameter(
            torch.full((CABECAS,), math.log(S_QK0)), requires_grad=aprendivel)
        self.log_s_u = nn.Parameter(
            torch.full((4 * D,), math.log(S_U0)), requires_grad=aprendivel)

    def matrizes(self):
        return [self.wq, self.wk, self.wv, self.wo, self.wu, self.wd]

    def atencao(self, h, mascara):
        B, T, _ = h.shape
        def cab(w):
            return norm((h @ w.t()).view(B, T, CABECAS, DH)).transpose(1, 2)
        q, k, v = cab(self.wq), cab(self.wk), cab(self.wv)
        logits = (q @ k.transpose(-2, -1)) * self.log_s_qk.exp().view(1, CABECAS, 1, 1)
        pesos = F.softmax(logits + mascara, dim=-1)
        saida = (pesos @ v).transpose(1, 2).reshape(B, T, D)
        return norm(saida @ self.wo.t())

    def mlp(self, h):
        u = F.gelu((h @ self.wu.t()) * self.log_s_u.exp())
        return norm(u @ self.wd.t())

    def forward(self, h, mascara):
        h_a = self.atencao(h, mascara)
        h = norm(h + (ALFA_A0 * self.a_a.exp()) * (h_a - h))
        h_m = self.mlp(h)
        return norm(h + (ALFA_M0 * self.a_m.exp()) * (h_m - h))


class NGPT(nn.Module):
    def __init__(self, aprendivel):
        super().__init__()
        self.emb = nn.Parameter(torch.empty(VOCAB, D))
        self.pos = nn.Parameter(torch.empty(CTX, D))
        self.blocos = nn.ModuleList(BlocoNGPT(aprendivel) for _ in range(CAMADAS))
        self.log_s_z = nn.Parameter(
            torch.tensor(math.log(S_Z0)), requires_grad=aprendivel)
        self.desvio_oculto = 0.0

    def matrizes(self):
        ms = [self.emb, self.pos]
        for b in self.blocos:
            ms += b.matrizes()
        return ms

    @torch.no_grad()
    def renormalizar(self):
        for w in self.matrizes():
            w.copy_(norm(w))

    def forward(self, x):
        T = x.size(1)
        mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = norm(self.emb[x] + self.pos[:T])
        desvios = []
        for bloco in self.blocos:
            h = bloco(h, mascara)
            with torch.no_grad():
                desvios.append(float((h.norm(dim=-1) - 1).abs().max()))
        self.desvio_oculto = max(desvios) if desvios else 0.0
        return self.log_s_z.exp() * (h @ self.emb.t())


def construir_ngpt(estado, aprendivel):
    """Init emparelhada: mesmas matrizes do controlo, linhas normalizadas."""
    m = NGPT(aprendivel)
    with torch.no_grad():
        m.emb.copy_(estado["emb.weight"])
        m.pos.copy_(estado["pos.weight"])
        for i, bloco in enumerate(m.blocos):
            p = f"blocos.{i}."
            w_qkv = estado[p + "atn.in_proj_weight"]
            bloco.wq.copy_(w_qkv[:D]); bloco.wk.copy_(w_qkv[D:2 * D])
            bloco.wv.copy_(w_qkv[2 * D:])
            bloco.wo.copy_(estado[p + "atn.out_proj.weight"])
            bloco.wu.copy_(estado[p + "mlp.0.weight"])
            bloco.wd.copy_(estado[p + "mlp.2.weight"])
    m.renormalizar()
    return m


@torch.no_grad()
def metricas_normas(modelo):
    desvio_linhas = max(float((w.norm(dim=-1) - 1).abs().max())
                        for w in modelo.matrizes())
    alfa_a = torch.cat([ALFA_A0 * b.a_a.exp() for b in modelo.blocos])
    alfa_m = torch.cat([ALFA_M0 * b.a_m.exp() for b in modelo.blocos])
    def resumo(t):
        return {"media": round(float(t.mean()), 4),
                "min": round(float(t.min()), 4),
                "max": round(float(t.max()), 4)}
    return {"desvio_max_norma_linhas": desvio_linhas,
            "desvio_max_norma_oculta": modelo.desvio_oculto,
            "alfa_a": resumo(alfa_a), "alfa_m": resumo(alfa_m),
            "s_qk_media": round(float(torch.cat(
                [b.log_s_qk.exp() for b in modelo.blocos]).mean()), 4),
            "s_u_media": round(float(torch.cat(
                [b.log_s_u.exp() for b in modelo.blocos]).mean()), 4),
            "s_z": round(float(modelo.log_s_z.exp()), 4)}


@torch.no_grad()
def avaliar(modelo, val, batch):
    modelo.eval()
    ger = torch.Generator().manual_seed(1234)
    perdas = []
    for _ in range(16):
        x, y = base.lote(val, batch, CTX, ger)
        perdas.append(F.cross_entropy(
            modelo(x).reshape(-1, VOCAB), y.reshape(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def treinar(braco, seed, cfg, val, modulos, estado):
    if braco == "controlo":
        modelo = base.Transformer(D, CAMADAS, CABECAS, CTX)
        modelo.load_state_dict(copy.deepcopy(estado))
        params = list(modelo.parameters())
        com = [p for p in params if p.dim() >= 2]
        sem = [p for p in params if p.dim() < 2]
        opt = torch.optim.AdamW(
            [{"params": com, "weight_decay": 0.1},
             {"params": sem, "weight_decay": 0.0}],
            lr=LR, betas=(0.9, 0.95))
        esperado = PARAMS_CONTROLO
    else:
        modelo = construir_ngpt(estado, aprendivel=(braco == "ngpt-elr"))
        params = [p for p in modelo.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95),
                                weight_decay=0.0)
        esperado = PARAMS_NGPT
    n_params = sum(p.numel() for p in modelo.parameters())
    assert n_params == esperado, f"{braco}: {n_params} != {esperado}"
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    grad_norms, t0 = [], time.perf_counter()
    for _ in range(PASSOS):
        x, y = lote(modulos["treino"], cfg["batch"], CTX, ger,
                    ALFA_AMOSTRA, contagens)
        loss = F.cross_entropy(modelo(x).reshape(-1, VOCAB), y.reshape(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norms.append(float(torch.nn.utils.clip_grad_norm_(params, 1.0)))
        opt.step()
        if braco != "controlo":
            modelo.renormalizar()
    dt = time.perf_counter() - t0
    v = avaliar(modelo, val, cfg["batch"])
    res = {"condicao": braco, "seed": seed, "passos": PASSOS,
           "params": n_params, "loss_validacao": round(v, 4),
           "tempo_s": round(dt, 2),
           "tempo_passo_ms": round(1000 * dt / PASSOS, 2),
           "grad_norm_media": round(sum(grad_norms) / len(grad_norms), 4),
           "grad_norm_max": round(max(grad_norms), 4)}
    if braco != "controlo":
        res["normas"] = metricas_normas(modelo)
    return res


def main():
    torch.set_num_threads(2)
    cfg = dict(d=D, camadas=CAMADAS, cabecas=CABECAS, ctx=CTX, batch=8)
    assert params_ngpt() == PARAMS_NGPT
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "1500"))
    assert seed in SEEDS, f"seed {seed} fora de 1500-1511"
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    assert sum(p.numel() for p in m0.parameters()) == PARAMS_CONTROLO
    estado = copy.deepcopy(m0.state_dict())
    rot = seed % len(BRACOS)
    ordem = BRACOS[rot:] + BRACOS[:rot]
    res = []
    for braco in ordem:
        try:
            r = treinar(braco, seed, cfg, val, modulos, estado)
        except Exception as e:
            r = {"condicao": braco, "seed": seed,
                 "erro": f"{type(e).__name__}: {e}"}
        res.append(r)
    Path("ngpt.json").write_text(json.dumps(
        {"experimento": "NGPT-LITE-SCREENING", "seed": seed, "ordem": ordem,
         "config": cfg, "corpus_hash_global": corpus["hash_global"],
         "resultados": res}, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao']} tempo={r['tempo_s']}"),
              flush=True)


if __name__ == "__main__":
    main()
