"""MoE-Lite screening (preparado 2026-12-20, nao lancado). Ver FREEZE.md.
Total de parametros EXATAMENTE constante (21.441.792) nos 5 bracos:
FFN densa 384->1536->384 por bloco e substituida por caminho partilhado
384->512->384 + 4 especialistas 384->255->384 + router 384->4.
Conta/bloco: denso 1.181.568; MoE 769*(512+4*255)+3.460 = 1.181.568.
Bracos: denso, moe-top1, moe-top2, moe-top1-aux0, denso-tempoeq.
Seeds 800-811, 600 passos, alfa 0,1, AdamW lr 1e-3 constante.
Router agrupado vetorizado: tokens ordenados por especialista,
reshape com padding de capacidade fixa [E,cap,d], bmm empilhado.
Sem loop Python por especialista; overflow de capacidade nao e
descartado em silencio: contribuicao roteada omitida e fracao registada
(o caminho partilhado cobre sempre todos os tokens)."""
import copy, json, math, os, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import exp0003 as base
from alfa_confirm import lote

PARAMS = 21_441_792
ALFA, LR, PASSOS = 0.1, 1e-3, 600
SEEDS = list(range(800, 812))
BRACOS = ["denso", "moe-top1", "moe-top2", "moe-top1-aux0", "denso-tempoeq"]
E, H_SHARED, H_EXP = 4, 512, 255
CAP_FATOR = 1.5
AUX_COEF = 0.01


def params_bloco_ffn():
    denso = 769 * 1536 + 384
    moe = 769 * (H_SHARED + E * H_EXP) + 384 + E * 384 + (384 * E + E)
    return denso, moe


def flops_ativos_token(braco, d=384, camadas=12):
    """MACs/token aproximados (forward): atencao+projecoes fixas +
    FFN ativa. Denso FFN=2*d*1536; top1=2*d*(512+255); top2=2*d*(512+510).
    Padding de capacidade multiplica so a parte roteada por CAP_FATOR
    no pior caso de ocupacao cheia; registado a parte."""
    fixo = camadas * (4 * d * d + 2 * 128 * d)
    if braco.startswith("denso"):
        ffn = camadas * 2 * d * 1536
    else:
        k = 2 if "top2" in braco else 1
        ffn = camadas * 2 * d * (H_SHARED + k * H_EXP)
    return {"macs_fixo": fixo, "macs_ffn_ativo": ffn,
            "macs_total": fixo + ffn,
            "razao_ffn_vs_denso": ffn / (camadas * 2 * d * 1536)}


class MoEFFN(nn.Module):
    def __init__(self, d, k, aux_coef=AUX_COEF):
        super().__init__()
        self.d, self.k, self.aux_coef = d, k, aux_coef
        self.router = nn.Linear(d, E)
        self.shared1 = nn.Linear(d, H_SHARED)
        self.shared2 = nn.Linear(H_SHARED, d)
        self.w1 = nn.Parameter(torch.empty(E, d, H_EXP))
        self.b1 = nn.Parameter(torch.zeros(E, H_EXP))
        self.w2 = nn.Parameter(torch.empty(E, H_EXP, d))
        self.b2 = nn.Parameter(torch.zeros(E, d))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)
        self.stats = None

    def forward(self, x):
        B, T, d = x.shape
        N = B * T
        xf = x.reshape(N, d)
        logits = self.router(xf)
        probs = F.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.k, dim=-1)
        pesos = topv / topv.sum(dim=-1, keepdim=True)
        # aux Switch: E * sum(f_i * P_i)
        with torch.no_grad():
            onehot = F.one_hot(topi, E).float().sum(dim=1)
            frac = onehot.mean(dim=0) / self.k
        aux = E * (frac.detach() * probs.mean(dim=0)).sum()
        # agrupamento vetorizado: achatar atribuicoes (token, especialista)
        tok = torch.arange(N).repeat_interleave(self.k)
        esp = topi.reshape(-1)
        w = pesos.reshape(-1)
        ordem = torch.argsort(esp, stable=True)
        esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
        contagens = torch.bincount(esp_s, minlength=E)
        inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                             contagens.cumsum(0)[:-1]])
        pos = torch.arange(N * self.k) - inicios[esp_s]
        cap = math.ceil(CAP_FATOR * self.k * N / E)
        dentro = pos < cap
        # tensor agrupado com padding [E,cap,d]
        agrupado = xf.new_zeros(E, cap, d)
        agrupado[esp_s[dentro], pos[dentro]] = xf[tok_s[dentro]]
        h = torch.bmm(agrupado, self.w1) + self.b1.unsqueeze(1)
        h = F.gelu(h)
        y = torch.bmm(h, self.w2) + self.b2.unsqueeze(1)  # [E,cap,d]
        saida = xf.new_zeros(N, d)
        contrib = y[esp_s[dentro], pos[dentro]] * w_s[dentro].unsqueeze(1)
        saida.index_add_(0, tok_s[dentro], contrib)
        saida = saida + self.shared2(F.gelu(self.shared1(xf)))
        with torch.no_grad():
            p = probs.mean(dim=0)
            self.stats = {
                "utilizacao": [round(v, 4) for v in frac.tolist()],
                "entropia_router": round(float(-(p * p.clamp_min(1e-9).log()).sum()), 4),
                "equilibrio_max_min": round(float(frac.max() / frac.min().clamp_min(1e-9)), 3),
                "fracao_overflow": round(float(1 - dentro.float().mean()), 4),
                "aux": round(float(aux), 4)}
        return saida.reshape(B, T, d), self.aux_coef * aux


class BlocoMoE(nn.Module):
    def __init__(self, bloco_denso, k, aux_coef):
        super().__init__()
        self.ln1, self.ln2 = bloco_denso.ln1, bloco_denso.ln2
        self.atn = bloco_denso.atn
        self.ffn = MoEFFN(384, k, aux_coef)

    def forward(self, x, mascara):
        h = self.ln1(x)
        x = x + self.atn(h, h, h, attn_mask=mascara, need_weights=False)[0]
        y, aux = self.ffn(self.ln2(x))
        return x + y, aux


def construir(braco, cfg, estado, seed):
    modelo = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    modelo.load_state_dict(copy.deepcopy(estado))
    if braco.startswith("denso"):
        return modelo, None
    k = 2 if "top2" in braco else 1
    aux = 0.0 if braco.endswith("aux0") else AUX_COEF
    torch.manual_seed(seed + 555)  # router/especialistas: init comum entre bracos MoE
    blocos = nn.ModuleList()
    for bloco in modelo.blocos:
        bm = BlocoMoE(bloco, k, aux)
        # init emparelhada: fatias da FFN densa (512 partilhado + 4x255=1532)
        w_up = bloco.mlp[0].weight.detach()      # [1536,384]
        b_up = bloco.mlp[0].bias.detach()
        w_dn = bloco.mlp[2].weight.detach()      # [384,1536]
        b_dn = bloco.mlp[2].bias.detach()
        with torch.no_grad():
            bm.ffn.shared1.weight.copy_(w_up[:H_SHARED])
            bm.ffn.shared1.bias.copy_(b_up[:H_SHARED])
            bm.ffn.shared2.weight.copy_(w_dn[:, :H_SHARED])
            bm.ffn.shared2.bias.copy_(b_dn)
            for e in range(E):
                s = H_SHARED + e * H_EXP
                bm.ffn.w1[e].copy_(w_up[s:s + H_EXP].t())
                bm.ffn.b1[e].copy_(b_up[s:s + H_EXP])
                bm.ffn.w2[e].copy_(w_dn[:, s:s + H_EXP].t())
                bm.ffn.b2[e].zero_()
            nn.init.normal_(bm.ffn.router.weight, std=0.02)
            nn.init.zeros_(bm.ffn.router.bias)
        blocos.append(bm)
    modelo.blocos = blocos
    return modelo, blocos


def forward(modelo, blocos_moe, x):
    if blocos_moe is None:
        return modelo(x), 0.0
    T = x.size(1)
    mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
    h = modelo.emb(x) + modelo.pos(torch.arange(T))
    aux_total = 0.0
    for bloco in blocos_moe:
        h, aux = bloco(h, mascara)
        aux_total = aux_total + aux
    return modelo.saida(modelo.ln_f(h)), aux_total / len(blocos_moe)


@torch.no_grad()
def avaliar_moe(modelo, blocos_moe, val, cfg):
    modelo.eval()
    ger = torch.Generator().manual_seed(1234)
    perdas = []
    for _ in range(16):
        x, y = base.lote(val, cfg["batch"], cfg["ctx"], ger)
        logits, _ = forward(modelo, blocos_moe, x)
        perdas.append(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def treinar(braco, seed, cfg, val, modulos, estado, orcamento_s=None):
    modelo, blocos_moe = construir(braco, cfg, estado, seed)
    n_params = sum(p.numel() for p in modelo.parameters())
    assert n_params == PARAMS, f"{braco}: {n_params} != {PARAMS}"
    params = list(modelo.parameters())
    com = [p for p in params if p.dim() >= 2]
    sem = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": com, "weight_decay": 0.1}, {"params": sem, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    contagens = Counter()
    passo, t0 = 0, time.perf_counter()
    while True:
        if orcamento_s is None and passo >= PASSOS:
            break
        if orcamento_s is not None and passo >= 1 and \
                time.perf_counter() - t0 >= orcamento_s:
            break
        x, y = lote(modulos["treino"], cfg["batch"], cfg["ctx"], ger, ALFA, contagens)
        logits, aux = forward(modelo, blocos_moe, x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + aux
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        passo += 1
    dt = time.perf_counter() - t0
    v = avaliar_moe(modelo, blocos_moe, val, cfg)
    stats = None
    if blocos_moe is not None:
        stats = {"utilizacao_media": [round(sum(b.ffn.stats["utilizacao"][e]
                        for b in blocos_moe) / len(blocos_moe), 4) for e in range(E)],
                 "entropia_media": round(sum(b.ffn.stats["entropia_router"]
                        for b in blocos_moe) / len(blocos_moe), 4),
                 "overflow_medio": round(sum(b.ffn.stats["fracao_overflow"]
                        for b in blocos_moe) / len(blocos_moe), 4)}
    return {"condicao": braco, "seed": seed, "passos": passo,
            "params": n_params, "loss_validacao": round(v, 4),
            "tempo_s": round(dt, 2), "tempo_passo_ms": round(1000 * dt / passo, 2),
            **flops_ativos_token(braco), "router": stats}


def microbench(cfg):
    """Router agrupado vs FFN densa, formas reais, sem treinar."""
    torch.manual_seed(0)
    x = torch.randn(cfg["batch"], cfg["ctx"], cfg["d"])
    densa = nn.Sequential(nn.Linear(384, 1536), nn.GELU(), nn.Linear(1536, 384))
    saida = {}
    for nome, fn in [("densa", lambda: densa(x)),
                     ("moe-top1", lambda: MoEFFN(384, 1)(x)[0]),
                     ("moe-top2", lambda: MoEFFN(384, 2)(x)[0])]:
        fn()
        t0 = time.perf_counter()
        for _ in range(50):
            fn()
        saida[nome + "_ms"] = round(1000 * (time.perf_counter() - t0) / 50, 3)
    return saida


def main():
    torch.set_num_threads(2)
    cfg = dict(d=384, camadas=12, cabecas=6, ctx=128, batch=8)
    _, val, corpus, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "800"))
    assert seed in SEEDS, f"seed {seed} fora de 800-811"
    torch.manual_seed(seed)
    m0 = base.Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    assert sum(p.numel() for p in m0.parameters()) == PARAMS
    estado = copy.deepcopy(m0.state_dict())
    bench = microbench(cfg)
    fixos = BRACOS[:-1]
    rot = seed % len(fixos)
    ordem = fixos[rot:] + fixos[:rot]
    res, tempos = [], {}
    for braco in ordem:
        try:
            r = treinar(braco, seed, cfg, val, modulos, estado)
        except Exception as e:
            r = {"condicao": braco, "seed": seed, "erro": f"{type(e).__name__}: {e}"}
        res.append(r)
        if "tempo_s" in r:
            tempos[braco] = r["tempo_s"]
    try:
        res.append(treinar("denso-tempoeq", seed, cfg, val, modulos, estado,
                           orcamento_s=tempos["moe-top1"]))
    except Exception as e:
        res.append({"condicao": "denso-tempoeq", "seed": seed,
                    "erro": f"{type(e).__name__}: {e}"})
    Path("moe.json").write_text(json.dumps(
        {"experimento": "MOE-LITE-SCREENING", "seed": seed, "ordem": ordem,
         "config": cfg, "microbench": bench,
         "corpus_hash_global": corpus["hash_global"], "resultados": res}, indent=2))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao']} tempo={r['tempo_s']}"), flush=True)


if __name__ == "__main__":
    main()
