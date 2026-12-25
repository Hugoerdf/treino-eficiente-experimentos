"""SCALE-PROBE-01 CPU (preparado 2026-12-25, NAO publicado nem lancado;
BPE limpo a correr tem prioridade de fila).

Pergunta: qualidade cresce com P_total quando P_ativo/token fica
aproximadamente fixo? E o degrau de lei de escala ativa da maior prova
(50M funcional/5h; 10T total esparso/1 dia): sem inclinacao qualidade
vs log(P_total) a compute fixo, 10T total nao compra qualidade.

Arquitetura: MoE-Lite existente no projeto (moe-2026-12-20, top1,
shared 512 + especialistas h=255, router agrupado com padding de
capacidade 1.5x, aux Switch 0.01) generalizado em E. Nao e vencedor
promovido (MoE convencional arquivado como diagnostico; LatentMoE nao
promoveu): e o instrumento esparso elegivel ja medido no projeto.
  E=4  -> P_total  21.441.792 (identico ao denso 21,4M)
  E=16 -> P_total  49.790.208 (2,32x)
  E=64 -> P_total 163.183.872 (7,61x)
P_ativo/token (matmuls tocados) identico exceto router 384*E/bloco:
variacao E4->E64 <2,5% (assert no preflight).

Desenho: seeds novas 4800-4811, 3 bracos mesmo job/seed, ordem rodada,
600 passos, batch8, ctx128, alfa0,1, AdamW lr1e-3 constante, corpus
CPython congelado (hash assertado em exp0003.carregar_corpus).
Init emparelhada aninhada: tronco+shared+4 primeiros especialistas das
fatias da FFN densa da seed; especialistas extra e linhas extra do
router de fluxo seed+555 sequencial (E16 e prefixo de E64).
Batches: mesmo gerador seed+100000 por braco (dados identicos).

Medido por braco: P_total unico (data_ptr), P_ativo/token, FLOPs/token
fwd e fwd+bwd (estimativa declarada), memoria por componente (pesos/
grads/Adam m+v em bytes FP32 + RSS pico medido), routing (utilizacao,
entropia, overflow, cobertura acumulada, experts mortos), updates
(fracao de experts com grad != 0 por passo, norma de update amostrada),
throughput tok/s e latencia ms/passo p50/p95 (avaliacao fora do
relogio), loss validacao final (janelas fixas, batch32).

Gates pre-registados (analisar_scale_probe01.py):
  avanca: diff(E64-E4) medio <= -0,010 E vitorias >=8/12 E
          tempo/token E64 <=1,25x E4 E overflow E64 <5% E
          experts mortos E64 <25%.
  rejeita: diff medio >= +0,005.
  resto: inconclusivo.
Limites CPU: 2 threads, job <=120min, 0 GPU, custo zero.
"""
import copy, json, math, os, resource, sys, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import exp0003 as base

D, CAMADAS, CABECAS, CTX, BATCH = 384, 12, 6, 128, 8
H_SHARED, H_EXP, K = 512, 255, 1
CAP_FATOR, AUX_COEF = 1.5, 0.01
ALFA, LR, PASSOS = 0.1, 1e-3, 600
SEEDS = list(range(4800, 4812))
BRACOS = [("E4", 4), ("E16", 16), ("E64", 64)]
RESTO = 21_441_792 - CAMADAS * 1_181_568  # nao-FFN do denso 21,4M


def p_total(E):
    bloco = 769 * (H_SHARED + E * H_EXP) + 384 + E * 384 + (D * E + E)
    return RESTO + CAMADAS * bloco


def p_ativo_token(E):
    """Params de matmul tocados por token: atencao (QKV+out), FFN ativa
    (shared+top1), router, cabeca de saida (amarrada ao embedding).
    Embeddings de entrada contam 1 linha/token, nao a matriz."""
    atn = CAMADAS * 4 * D * D
    ffn = CAMADAS * 2 * D * (H_SHARED + K * H_EXP)
    router = CAMADAS * D * E
    cabeca = D * 256
    return atn + ffn + router + cabeca


def flops_token(E):
    """FLOPs/token estimados: 2*P_ativo (fwd matmuls) + atencao
    scores/valores 2*2*ctx*d por camada; treino ~= 3x fwd."""
    fwd = 2 * p_ativo_token(E) + CAMADAS * 4 * CTX * D
    return {"fwd": fwd, "fwd_bwd": 3 * fwd}


def memoria_componentes(E):
    p = p_total(E)
    return {"pesos_fp32_B": 4 * p, "grads_fp32_B": 4 * p,
            "adam_m_v_B": 8 * p, "estado_treino_B": 16 * p,
            "pesos_fp16_B": 2 * p, "pesos_int4_B": p // 2}


class MoEFFN(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.E = E
        self.router = nn.Linear(D, E)
        self.shared1 = nn.Linear(D, H_SHARED)
        self.shared2 = nn.Linear(H_SHARED, D)
        self.w1 = nn.Parameter(torch.empty(E, D, H_EXP))
        self.b1 = nn.Parameter(torch.zeros(E, H_EXP))
        self.w2 = nn.Parameter(torch.empty(E, H_EXP, D))
        self.b2 = nn.Parameter(torch.zeros(E, D))
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=0.02)
        self.stats = None
        self.cobertura = torch.zeros(E)  # atribuicoes acumuladas
        self.passos_com_grad = torch.zeros(E)

    def forward(self, x):
        B, T, d = x.shape
        N, E = B * T, self.E
        xf = x.reshape(N, d)
        probs = F.softmax(self.router(xf), dim=-1)
        topv, topi = probs.topk(K, dim=-1)
        pesos = topv / topv.sum(dim=-1, keepdim=True)
        with torch.no_grad():
            onehot = F.one_hot(topi, E).float().sum(dim=1)
            frac = onehot.mean(dim=0) / K
            self.cobertura += onehot.sum(dim=0)
        aux = E * (frac.detach() * probs.mean(dim=0)).sum()
        tok = torch.arange(N).repeat_interleave(K)
        esp, w = topi.reshape(-1), pesos.reshape(-1)
        ordem = torch.argsort(esp, stable=True)
        esp_s, tok_s, w_s = esp[ordem], tok[ordem], w[ordem]
        contagens = torch.bincount(esp_s, minlength=E)
        inicios = torch.cat([torch.zeros(1, dtype=torch.long),
                             contagens.cumsum(0)[:-1]])
        pos = torch.arange(N * K) - inicios[esp_s]
        cap = math.ceil(CAP_FATOR * K * N / E)
        dentro = pos < cap
        agrupado = xf.new_zeros(E, cap, d)
        agrupado[esp_s[dentro], pos[dentro]] = xf[tok_s[dentro]]
        h = F.gelu(torch.bmm(agrupado, self.w1) + self.b1.unsqueeze(1))
        y = torch.bmm(h, self.w2) + self.b2.unsqueeze(1)
        saida = xf.new_zeros(N, d)
        saida.index_add_(0, tok_s[dentro],
                         y[esp_s[dentro], pos[dentro]] * w_s[dentro].unsqueeze(1))
        saida = saida + self.shared2(F.gelu(self.shared1(xf)))
        with torch.no_grad():
            p = probs.mean(dim=0)
            self.stats = {
                "utilizacao": frac.tolist(),
                "entropia_router": float(-(p * p.clamp_min(1e-9).log()).sum()),
                "fracao_overflow": float(1 - dentro.float().mean()),
                "capacidade": cap}
        return saida.reshape(B, T, d), AUX_COEF * aux


class BlocoMoE(nn.Module):
    def __init__(self, bloco_denso, E):
        super().__init__()
        self.ln1, self.ln2 = bloco_denso.ln1, bloco_denso.ln2
        self.atn = bloco_denso.atn
        self.ffn = MoEFFN(E)

    def forward(self, x, mascara):
        h = self.ln1(x)
        x = x + self.atn(h, h, h, attn_mask=mascara, need_weights=False)[0]
        y, aux = self.ffn(self.ln2(x))
        return x + y, aux


def construir(E, estado, seed):
    modelo = base.Transformer(D, CAMADAS, CABECAS, CTX)
    modelo.load_state_dict(copy.deepcopy(estado))
    torch.manual_seed(seed + 555)  # fluxo aninhado: E16 prefixo de E64
    blocos = nn.ModuleList()
    for bloco in modelo.blocos:
        bm = BlocoMoE(bloco, E)
        w_up, b_up = bloco.mlp[0].weight.detach(), bloco.mlp[0].bias.detach()
        w_dn, b_dn = bloco.mlp[2].weight.detach(), bloco.mlp[2].bias.detach()
        with torch.no_grad():
            bm.ffn.shared1.weight.copy_(w_up[:H_SHARED])
            bm.ffn.shared1.bias.copy_(b_up[:H_SHARED])
            bm.ffn.shared2.weight.copy_(w_dn[:, :H_SHARED])
            bm.ffn.shared2.bias.copy_(b_dn)
            for e in range(E):
                if e < 4:  # fatias da FFN densa (init emparelhada)
                    s = H_SHARED + e * H_EXP
                    bm.ffn.w1[e].copy_(w_up[s:s + H_EXP].t())
                    bm.ffn.b1[e].copy_(b_up[s:s + H_EXP])
                    bm.ffn.w2[e].copy_(w_dn[:, s:s + H_EXP].t())
                    bm.ffn.b2[e].zero_()
                else:  # fluxo seed+555, sequencial => aninhado entre E
                    nn.init.normal_(bm.ffn.w1[e], std=0.02)
                    nn.init.zeros_(bm.ffn.b1[e])
                    nn.init.normal_(bm.ffn.w2[e], std=0.02)
                    nn.init.zeros_(bm.ffn.b2[e])
            nn.init.normal_(bm.ffn.router.weight, std=0.02)
            nn.init.zeros_(bm.ffn.router.bias)
        blocos.append(bm)
    modelo.blocos = blocos
    return modelo, blocos


def forward(modelo, blocos, x):
    T = x.size(1)
    mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
    h = modelo.emb(x) + modelo.pos(torch.arange(T))
    aux = 0.0
    for bloco in blocos:
        h, a = bloco(h, mascara)
        aux = aux + a
    return modelo.saida(modelo.ln_f(h)), aux / len(blocos)


def contar_unicos(modelo):
    vistos, total = set(), 0
    for p in modelo.parameters():
        if p.data_ptr() not in vistos:
            vistos.add(p.data_ptr())
            total += p.numel()
    return total


@torch.no_grad()
def avaliar(modelo, blocos, val):
    modelo.eval()
    ger = torch.Generator().manual_seed(1234)
    perdas = []
    for _ in range(4):  # 4 lotes de 32 = mesmas 128 janelas de 16x8
        x, y = base.lote(val, 32, CTX, ger)
        logits, _ = forward(modelo, blocos, x)
        perdas.append(F.cross_entropy(logits.reshape(-1, 256),
                                      y.reshape(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


def percentil(valores, q):
    s = sorted(valores)
    return s[min(len(s) - 1, int(q * len(s)))]


def treinar(nome, E, seed, val, modulos, estado):
    modelo, blocos = construir(E, estado, seed)
    n = contar_unicos(modelo)
    assert n == p_total(E), f"{nome}: {n} != {p_total(E)}"
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95))
    ger = torch.Generator().manual_seed(seed + 100000)
    base.CONTAGENS = {}
    tempos, normas_update = [], []
    t0 = time.perf_counter()
    for passo in range(PASSOS):
        tp = time.perf_counter()
        x, y = base.lote_modulos(modulos["treino"], ALFA, BATCH, CTX, ger)
        logits, aux = forward(modelo, blocos, x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)) + aux
        assert math.isfinite(loss.item()), f"loss nao finita {nome}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():  # experts que receberam grad neste passo
            for bloco in blocos:
                g = bloco.ffn.w1.grad
                if g is not None:
                    bloco.ffn.passos_com_grad += \
                        (g.abs().sum(dim=(1, 2)) > 0).float()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if passo % 100 == 0:  # norma do update amostrado (antes/depois)
            antes = blocos[0].ffn.w1.detach().clone()
            opt.step()
            normas_update.append(float(
                (blocos[0].ffn.w1.detach() - antes).norm()))
        else:
            opt.step()
        tempos.append(time.perf_counter() - tp)
    dt = time.perf_counter() - t0
    v = avaliar(modelo, blocos, val)  # fora do relogio de treino
    cob = torch.stack([b.ffn.cobertura for b in blocos])       # [L,E]
    grad = torch.stack([b.ffn.passos_com_grad for b in blocos])
    util = torch.tensor([b.ffn.stats["utilizacao"] for b in blocos])
    tokens = PASSOS * BATCH * CTX
    return {
        "condicao": nome, "E": E, "seed": seed, "passos": PASSOS,
        "p_total": n, "p_ativo_token": p_ativo_token(E),
        "flops_token": flops_token(E),
        "memoria": {**memoria_componentes(E),
                    "rss_pico_B": resource.getrusage(
                        resource.RUSAGE_SELF).ru_maxrss * 1024},
        "loss_validacao": round(v, 4),
        "tempo_treino_s": round(dt, 2),
        "tokens_s": round(tokens / dt, 1),
        "latencia_passo_ms": {"p50": round(1000 * percentil(tempos, .5), 2),
                              "p95": round(1000 * percentil(tempos, .95), 2)},
        "routing": {
            "utilizacao_media": round(float(util.mean()), 4),
            "utilizacao_min": round(float(util.min()), 4),
            "utilizacao_max": round(float(util.max()), 4),
            "entropia_media": round(sum(
                b.ffn.stats["entropia_router"] for b in blocos) / CAMADAS, 4),
            "overflow_medio": round(sum(
                b.ffn.stats["fracao_overflow"] for b in blocos) / CAMADAS, 4),
            "cobertura_min_atribuicoes": int(cob.min()),
            "experts_mortos_frac": round(float((cob == 0).float().mean()), 4)},
        "updates": {
            "experts_com_grad_frac_media": round(
                float((grad / PASSOS).mean()), 4),
            "experts_nunca_grad_frac": round(
                float((grad == 0).float().mean()), 4),
            "norma_update_w1_bloco0_amostras": [round(x, 5)
                                                for x in normas_update]},
    }


def preflight():
    torch.set_num_threads(2)
    _, _, info, _ = base.carregar_corpus()
    torch.manual_seed(4800)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    estado = copy.deepcopy(m0.state_dict())
    linhas = {}
    for nome, E in BRACOS:
        modelo, _ = construir(E, estado, 4800)
        n = contar_unicos(modelo)
        assert n == p_total(E), f"{nome}: {n} != {p_total(E)}"
        x = torch.randint(256, (2, CTX))
        logits, aux = forward(modelo, modelo.blocos, x)
        loss = F.cross_entropy(logits.reshape(-1, 256),
                               torch.randint(256, (2 * CTX,))) + aux
        loss.backward()
        assert math.isfinite(loss.item())
        linhas[nome] = {"E": E, "p_total": n,
                        "p_ativo_token": p_ativo_token(E),
                        "flops_token": flops_token(E),
                        "memoria": memoria_componentes(E)}
        del modelo
    var = (p_ativo_token(64) / p_ativo_token(4) - 1)
    assert var <= 0.025, f"P_ativo variou {var:.3%} > 2,5%"
    manifesto = {"experimento": "SCALE-PROBE-01", "corpus": info,
                 "seeds": SEEDS, "passos": PASSOS, "alfa": ALFA, "lr": LR,
                 "bracos": linhas, "variacao_p_ativo_E4_E64": round(var, 4),
                 "gates": {"avanca_diff_max": -0.010, "vitorias_min": 8,
                           "tempo_razao_max": 1.25, "overflow_max": 0.05,
                           "mortos_max": 0.25, "rejeita_diff_min": 0.005}}
    Path("scale-probe01-manifesto.json").write_text(
        json.dumps(manifesto, indent=1, ensure_ascii=False))
    print(json.dumps(manifesto, indent=1, ensure_ascii=False))


def main():
    if "--preflight" in sys.argv:
        preflight()
        return
    torch.set_num_threads(2)
    _, val, _, modulos = base.carregar_corpus()
    seed = int(os.environ.get("SEED", "4800"))
    assert seed in SEEDS, f"seed {seed} fora de 4800-4811"
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
    estado = copy.deepcopy(m0.state_dict())
    ordem = BRACOS[seed % 3:] + BRACOS[:seed % 3]  # ordem rodada
    resultados = []
    for nome, E in ordem:
        r = treinar(nome, E, seed, val, modulos, estado)
        resultados.append(r)
        Path("scale_probe01.json").write_text(json.dumps(
            {"seed": seed, "resultados": resultados}, indent=1,
            ensure_ascii=False))  # incremental: timeout custa 1 braco
        print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
