"""SCALE-PROBE-02 CPU (preparado 2026-12-25, NAO publicado nem treinado).

Correcao do SCALE-PROBE-01, rejeitado (run 51711166957): E64-E4
+0,0309 medio, 1/12 vitorias, E16 tambem pior (+0,0261), tempo/token
1,55x, overflow E64 15,0%, mortos 0. Pioria monotona com E = penalidade
sistematica do desenho, nao ruido. Diagnostico (RELATORIO.md):
 1. Horizonte fora do regime: 600 passos/614k tokens = 0,043
    tokens/param ativo; literatura MoE (Krajewski 2024, Tian 2025)
    diz que MoE ultrapassa tarde e o router mal aprendeu.
 2. Overflow 15%: capacidade 1,5x com 1024 tokens/passo e router
    imaturo deita fora a contribuicao do especialista em 15% dos
    tokens E64 (so shared fica) -- confunde total com perda de ativo.
 3. Init assimetrica: 4 especialistas fatias da FFN densa, restantes
    N(0,0,02) com escala diferente por matriz; E64 e quase todo
    "extra", E4 e todo "fatia".
 4. AdamW com weight decay 0,1 sobre TODOS os especialistas a cada
    passo, incluindo nao tocados (decaimento sem gradiente).
 5. Sem controlos: nem denso iso-ativo nem granularidade fina; sem
    cooldown (loss em LR constante, endpoint ruidoso); batch pequeno
    (16 atribuicoes/especialista/camada/passo em E64).

Correcoes (instrumento novo, bundle declarado -- nao e a mesma receita):
 - Tronco WSD: warmup 50 + LR constante 1e-3, 900 passos batch16
   (1,84M tokens, 3x o probe-01; 28,8k atribuicoes/especialista E64),
   checkpoints crus 225/450/900 na MESMA trajetoria (leitura P3:
   inclinacao vs horizonte) + ramo cooldown 180 passos (1-sqrt) a
   partir do passo 900 com estado do otimizador copiado (Haegele
   2024). Comparacao final entre bracos a tokens iguais (1080 passos).
 - Balanceamento aux-loss-free por bias no router (sem aux Switch),
   capacidade 1,25x; gate overflow <2%.
 - Init aninhada simetrica: FFN virtual por camada (largura
   512+16320) com escala por elemento da FFN densa 21,4M; shared e
   especialistas sao fatias dela em todos os bracos (E4 prefixo de
   E64; G128 reparte a mesma regiao em 128 fatias de 127).
 - Weight decay 0 em especialistas e router (parametros esparsos).
 - Bracos: E4C (total 21,4M), E64C (163,2M), G128 (128 especialistas
   h=127 top-2; total EXATAMENTE igual a E64C, ativo +2,0% so pelo
   router -- granularidade fina a total constante, P4), DENSO-A
   (denso h=768, ativo -0,06% vs E4C -- controlo iso-ativo).
 - Seeds novas 5600-5607 (8). Jobs por par: A=(E4C,E64C) mesma
   maquina (diff primaria + tempo), B=(DENSO-A,G128); ordem alternada
   por paridade da seed. Init e batches identicos entre bracos/jobs
   (mesmos geradores); diffs de loss entre jobs sao pareadas por
   seed, tempos entre jobs NAO sao comparaveis (declarado).
 - Corpus CPython congelado, hash assertado em exp0003.carregar_corpus.

Gates pre-registados (analisar_scale_probe02.py): ver RELATORIO.md.
Limites CPU: 2 threads, job <=300min, 0 GPU, custo zero, quota
Kaggle intacta.
"""
import copy, json, math, os, resource, sys, time
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import exp0003 as base
except ImportError:  # testes locais sem torch: so formulas/constantes
    torch = nn = F = base = None

D, CAMADAS, CABECAS, CTX, BATCH = 384, 12, 6, 128, 16
H_SHARED = 512
CAP_FATOR, BIAS_GAMMA = 1.25, 0.001
ALFA, LR = 0.1, 1e-3
WARMUP, TRONCO, COOLDOWN = 50, 900, 180
CHECKPOINTS = [225, 450, 900]
SEEDS = list(range(5600, 5608))
# nome: (E, h_exp, K) ; E=0 => denso iso-ativo h=768
BRACOS = {"E4C": (4, 255, 1), "E64C": (64, 255, 1),
          "G128": (128, 127, 2), "DENSO-A": (0, 768, 0)}
PARES = {"A": ["E4C", "E64C"], "B": ["DENSO-A", "G128"]}
RESTO = 21_441_792 - CAMADAS * 1_181_568  # nao-FFN do denso 21,4M
LARGURA_VIRTUAL = H_SHARED + 64 * 255     # regiao shared+especialistas


def p_total(nome):
    E, h, K = BRACOS[nome]
    if E == 0:
        bloco = 769 * h + 384
    else:
        bloco = 769 * (H_SHARED + E * h) + 384 + E * D + (D * E + E)
    return RESTO + CAMADAS * bloco


def p_ativo_token(nome):
    E, h, K = BRACOS[nome]
    atn = CAMADAS * 4 * D * D
    largura_ativa = h if E == 0 else H_SHARED + K * h
    ffn = CAMADAS * 2 * D * largura_ativa
    router = CAMADAS * D * E
    return atn + ffn + router + D * 256


def flops_token(nome):
    fwd = 2 * p_ativo_token(nome) + CAMADAS * 4 * CTX * D
    return {"fwd": fwd, "fwd_bwd": 3 * fwd}


def memoria_componentes(nome):
    p = p_total(nome)
    return {"pesos_fp32_B": 4 * p, "grads_fp32_B": 4 * p,
            "adam_m_v_B": 8 * p, "estado_treino_B": 16 * p}


def lr_no_passo(passo, fase="tronco"):
    if fase == "cooldown":
        return LR * (1 - math.sqrt(passo / COOLDOWN))
    if passo < WARMUP:
        return LR * (passo + 1) / WARMUP
    return LR


if torch is not None:

    class MoEFFN(nn.Module):
        """Shared + especialistas top-K, balanceamento por bias
        (aux-loss-free), capacidade CAP_FATOR com overflow medido."""

        def __init__(self, E, h_exp, K):
            super().__init__()
            self.E, self.h, self.K = E, h_exp, K
            self.router = nn.Linear(D, E)
            self.shared1 = nn.Linear(D, H_SHARED)
            self.shared2 = nn.Linear(H_SHARED, D)
            self.w1 = nn.Parameter(torch.empty(E, D, h_exp))
            self.b1 = nn.Parameter(torch.zeros(E, h_exp))
            self.w2 = nn.Parameter(torch.empty(E, h_exp, D))
            self.b2 = nn.Parameter(torch.zeros(E, D))
            self.register_buffer("bias", torch.zeros(E))
            self.cobertura = torch.zeros(E)
            self.passos_com_grad = torch.zeros(E)
            self.overflow_acum, self.atribuicoes_acum = 0.0, 0
            self.stats = None

        def forward(self, x, treino=True):
            B, T, d = x.shape
            N, E, K = B * T, self.E, self.K
            xf = x.reshape(N, d)
            logits = self.router(xf)
            probs = F.softmax(logits, dim=-1)
            # selecao com bias, pesos de combinacao sem bias
            topi = (logits + self.bias).topk(K, dim=-1).indices
            pesos = probs.gather(1, topi)
            pesos = pesos / pesos.sum(dim=-1, keepdim=True)
            with torch.no_grad():
                onehot = F.one_hot(topi, E).float().sum(dim=1)
                frac = onehot.mean(dim=0) / K
                if treino:
                    self.cobertura += onehot.sum(dim=0)
                    # bias sobe para especialista subutilizado
                    self.bias += BIAS_GAMMA * torch.sign(1.0 / E - frac)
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
                             y[esp_s[dentro], pos[dentro]]
                             * w_s[dentro].unsqueeze(1))
            saida = saida + self.shared2(F.gelu(self.shared1(xf)))
            with torch.no_grad():
                p = probs.mean(dim=0)
                ov = float(1 - dentro.float().mean())
                if treino:
                    self.overflow_acum += ov * N * K
                    self.atribuicoes_acum += N * K
                self.stats = {
                    "utilizacao": frac.tolist(),
                    "entropia_router": float(
                        -(p * p.clamp_min(1e-9).log()).sum()),
                    "fracao_overflow": ov, "capacidade": cap,
                    "bias_min": float(self.bias.min()),
                    "bias_max": float(self.bias.max())}
            return saida.reshape(B, T, d)

    class BlocoMoE(nn.Module):
        def __init__(self, bloco_denso, E, h_exp, K):
            super().__init__()
            self.ln1, self.ln2 = bloco_denso.ln1, bloco_denso.ln2
            self.atn = bloco_denso.atn
            self.ffn = MoEFFN(E, h_exp, K)

        def forward(self, x, mascara, treino=True):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            return x + self.ffn(self.ln2(x), treino=treino)

    class BlocoDenso(nn.Module):
        def __init__(self, bloco_denso, h):
            super().__init__()
            self.ln1, self.ln2 = bloco_denso.ln1, bloco_denso.ln2
            self.atn = bloco_denso.atn
            self.mlp = nn.Sequential(nn.Linear(D, h), nn.GELU(),
                                     nn.Linear(h, D))

        def forward(self, x, mascara, treino=True):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            return x + self.mlp(self.ln2(x))

    def ffn_virtual(seed):
        """Por camada: w_up [LARGURA_VIRTUAL, D], w_dn [D, LARGURA]
        com escala por elemento da FFN densa (U +-1/sqrt(fan_in))."""
        ger = torch.Generator().manual_seed(seed + 777)
        camadas = []
        for _ in range(CAMADAS):
            w_up = (torch.rand(LARGURA_VIRTUAL, D, generator=ger) * 2 - 1) \
                / math.sqrt(D)
            w_dn = (torch.rand(D, LARGURA_VIRTUAL, generator=ger) * 2 - 1) \
                / math.sqrt(1536)
            camadas.append((w_up, w_dn))
        return camadas

    def construir(nome, estado, seed):
        E, h_exp, K = BRACOS[nome]
        modelo = base.Transformer(D, CAMADAS, CABECAS, CTX)
        modelo.load_state_dict(copy.deepcopy(estado))
        virtuais = ffn_virtual(seed)
        blocos = nn.ModuleList()
        for i, bloco in enumerate(modelo.blocos):
            w_up, w_dn = virtuais[i]
            with torch.no_grad():
                if E == 0:
                    bm = BlocoDenso(bloco, h_exp)
                    bm.mlp[0].weight.copy_(w_up[:h_exp])
                    bm.mlp[0].bias.zero_()
                    bm.mlp[2].weight.copy_(w_dn[:, :h_exp])
                    bm.mlp[2].bias.zero_()
                else:
                    bm = BlocoMoE(bloco, E, h_exp, K)
                    bm.ffn.shared1.weight.copy_(w_up[:H_SHARED])
                    bm.ffn.shared1.bias.zero_()
                    bm.ffn.shared2.weight.copy_(w_dn[:, :H_SHARED])
                    bm.ffn.shared2.bias.zero_()
                    for e in range(E):
                        s = H_SHARED + e * h_exp
                        bm.ffn.w1[e].copy_(w_up[s:s + h_exp].t())
                        bm.ffn.b1[e].zero_()
                        bm.ffn.w2[e].copy_(w_dn[:, s:s + h_exp].t())
                        bm.ffn.b2[e].zero_()
                    ger = torch.Generator().manual_seed(seed + 555 + i)
                    bm.ffn.router.weight.copy_(
                        torch.randn(E, D, generator=ger) * 0.02)
                    bm.ffn.router.bias.zero_()
            blocos.append(bm)
        modelo.blocos = blocos
        return modelo, blocos

    def forward(modelo, blocos, x, treino=True):
        T = x.size(1)
        mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = modelo.emb(x) + modelo.pos(torch.arange(T))
        for bloco in blocos:
            h = bloco(h, mascara, treino=treino)
        return modelo.saida(modelo.ln_f(h))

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
        for _ in range(4):
            x, y = base.lote(val, 32, CTX, ger)
            logits = forward(modelo, blocos, x, treino=False)
            perdas.append(F.cross_entropy(
                logits.reshape(-1, 256), y.reshape(-1)).item())
        modelo.train()
        return sum(perdas) / len(perdas)

    def percentil(valores, q):
        s = sorted(valores)
        return s[min(len(s) - 1, int(q * len(s)))]

    def grupos_otimizador(modelo, blocos, nome):
        """wd 0,1 so no tronco denso; especialistas/router/shared sem
        decay (parametros esparsos nao decaem sem gradiente)."""
        esparsos = set()
        for bloco in blocos:
            if isinstance(bloco, BlocoMoE):
                for p in bloco.ffn.parameters():
                    esparsos.add(id(p))
        com_wd = [p for p in modelo.parameters()
                  if p.dim() >= 2 and id(p) not in esparsos]
        sem_wd = [p for p in modelo.parameters()
                  if p.dim() < 2 or id(p) in esparsos]
        return [{"params": com_wd, "weight_decay": 0.1},
                {"params": sem_wd, "weight_decay": 0.0}]

    def treinar(nome, seed, val, modulos, estado):
        modelo, blocos = construir(nome, estado, seed)
        n = contar_unicos(modelo)
        assert n == p_total(nome), f"{nome}: {n} != {p_total(nome)}"
        params = list(modelo.parameters())
        opt = torch.optim.AdamW(grupos_otimizador(modelo, blocos, nome),
                                lr=LR, betas=(0.9, 0.95))
        ger = torch.Generator().manual_seed(seed + 100000)
        base.CONTAGENS = {}
        tempos, losses_ckpt = [], {}
        t0 = time.perf_counter()
        for passo in range(TRONCO):
            tp = time.perf_counter()
            for g in opt.param_groups:
                g["lr"] = lr_no_passo(passo)
            x, y = base.lote_modulos(modulos["treino"], ALFA, BATCH, CTX, ger)
            logits = forward(modelo, blocos, x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            assert math.isfinite(loss.item()), f"loss nao finita {nome}"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for bloco in blocos:
                    if isinstance(bloco, BlocoMoE):
                        g = bloco.ffn.w1.grad
                        if g is not None:
                            bloco.ffn.passos_com_grad += \
                                (g.abs().sum(dim=(1, 2)) > 0).float()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tempos.append(time.perf_counter() - tp)
            if passo + 1 in CHECKPOINTS:
                losses_ckpt[str(passo + 1)] = round(
                    avaliar(modelo, blocos, val), 4)  # fora do relogio
        dt_tronco = time.perf_counter() - t0
        # ramo cooldown: copia modelo+otimizador, dados continuam do
        # mesmo gerador (passos 900..1079 identicos entre bracos)
        modelo_cd = copy.deepcopy(modelo)
        blocos_cd = modelo_cd.blocos
        opt_cd = torch.optim.AdamW(
            grupos_otimizador(modelo_cd, blocos_cd, nome),
            lr=LR, betas=(0.9, 0.95))
        opt_cd.load_state_dict(copy.deepcopy(opt.state_dict()))
        params_cd = list(modelo_cd.parameters())
        t1 = time.perf_counter()
        for passo in range(COOLDOWN):
            for g in opt_cd.param_groups:
                g["lr"] = lr_no_passo(passo, "cooldown")
            x, y = base.lote_modulos(modulos["treino"], ALFA, BATCH, CTX, ger)
            logits = forward(modelo_cd, blocos_cd, x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            assert math.isfinite(loss.item()), f"loss cd nao finita {nome}"
            opt_cd.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_cd, 1.0)
            opt_cd.step()
        dt_cd = time.perf_counter() - t1
        loss_final = avaliar(modelo_cd, blocos_cd, val)
        resultado = {
            "condicao": nome, "seed": seed,
            "p_total": n, "p_ativo_token": p_ativo_token(nome),
            "flops_token": flops_token(nome),
            "memoria": {**memoria_componentes(nome),
                        "rss_pico_B": resource.getrusage(
                            resource.RUSAGE_SELF).ru_maxrss * 1024},
            "loss_checkpoints_tronco": losses_ckpt,
            "loss_final_cooldown": round(loss_final, 4),
            "tokens_tronco": TRONCO * BATCH * CTX,
            "tokens_total": (TRONCO + COOLDOWN) * BATCH * CTX,
            "tempo_tronco_s": round(dt_tronco, 2),
            "tempo_cooldown_s": round(dt_cd, 2),
            "tokens_s_tronco": round(TRONCO * BATCH * CTX / dt_tronco, 1),
            "latencia_passo_ms": {
                "p50": round(1000 * percentil(tempos, .5), 2),
                "p95": round(1000 * percentil(tempos, .95), 2)},
        }
        if BRACOS[nome][0] > 0:
            cob = torch.stack([b.ffn.cobertura for b in blocos])
            grad = torch.stack([b.ffn.passos_com_grad for b in blocos])
            util = torch.tensor([b.ffn.stats["utilizacao"] for b in blocos])
            ov = sum(b.ffn.overflow_acum for b in blocos) / \
                max(1, sum(b.ffn.atribuicoes_acum for b in blocos))
            resultado["routing"] = {
                "overflow_medio_tronco": round(float(ov), 4),
                "utilizacao_min": round(float(util.min()), 4),
                "utilizacao_max": round(float(util.max()), 4),
                "entropia_media": round(sum(
                    b.ffn.stats["entropia_router"] for b in blocos)
                    / CAMADAS, 4),
                "bias_min": round(min(b.ffn.stats["bias_min"]
                                      for b in blocos), 4),
                "bias_max": round(max(b.ffn.stats["bias_max"]
                                      for b in blocos), 4),
                "cobertura_min_atribuicoes": int(cob.min()),
                "experts_mortos_frac": round(
                    float((cob == 0).float().mean()), 4),
                "experts_com_grad_frac_media": round(
                    float((grad / TRONCO).mean()), 4),
                "experts_nunca_grad_frac": round(
                    float((grad == 0).float().mean()), 4)}
        return resultado

    def preflight():
        torch.set_num_threads(2)
        _, _, info, _ = base.carregar_corpus()
        torch.manual_seed(5600)
        m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
        estado = copy.deepcopy(m0.state_dict())
        linhas = {}
        for nome in BRACOS:
            modelo, _ = construir(nome, estado, 5600)
            n = contar_unicos(modelo)
            assert n == p_total(nome), f"{nome}: {n} != {p_total(nome)}"
            x = torch.randint(256, (2, CTX))
            logits = forward(modelo, modelo.blocos, x)
            loss = F.cross_entropy(logits.reshape(-1, 256),
                                   torch.randint(256, (2 * CTX,)))
            loss.backward()
            assert math.isfinite(loss.item())
            linhas[nome] = {"p_total": n,
                            "p_ativo_token": p_ativo_token(nome),
                            "flops_token": flops_token(nome),
                            "memoria": memoria_componentes(nome)}
            del modelo
        assert p_total("G128") == p_total("E64C"), "G128 nao iso-total"
        var = p_ativo_token("E64C") / p_ativo_token("E4C") - 1
        assert var <= 0.025, f"P_ativo E64/E4 variou {var:.3%}"
        manifesto = {
            "experimento": "SCALE-PROBE-02", "corpus": info,
            "seeds": SEEDS, "tronco_passos": TRONCO,
            "cooldown_passos": COOLDOWN, "batch": BATCH,
            "checkpoints": CHECKPOINTS, "alfa": ALFA, "lr": LR,
            "warmup": WARMUP, "cap_fator": CAP_FATOR,
            "bias_gamma": BIAS_GAMMA, "bracos": linhas,
            "pares": PARES,
            "gates": {"avanca_diff_final_max": -0.010, "vitorias_min": 6,
                      "overflow_max": 0.02, "mortos_max": 0.10,
                      "tempo_razao_max": 1.30, "rejeita_diff_min": 0.005,
                      "melhoria_horizonte_min": -0.010,
                      "granularidade_diff_max": -0.005}}
        Path("scale-probe02-manifesto.json").write_text(
            json.dumps(manifesto, indent=1, ensure_ascii=False))
        print(json.dumps(manifesto, indent=1, ensure_ascii=False))

    def main():
        if "--preflight" in sys.argv:
            preflight()
            return
        torch.set_num_threads(2)
        _, val, _, modulos = base.carregar_corpus()
        seed = int(os.environ.get("SEED", "5600"))
        par = os.environ.get("PAR", "A")
        assert seed in SEEDS, f"seed {seed} fora de 5600-5607"
        assert par in PARES, f"par {par} invalido"
        torch.manual_seed(seed)
        m0 = base.Transformer(D, CAMADAS, CABECAS, CTX)
        estado = copy.deepcopy(m0.state_dict())
        ordem = list(PARES[par])
        if seed % 2 == 1:
            ordem.reverse()  # ordem alternada entre seeds
        resultados = []
        for nome in ordem:
            r = treinar(nome, seed, val, modulos, estado)
            resultados.append(r)
            Path("scale_probe02.json").write_text(json.dumps(
                {"seed": seed, "par": par, "resultados": resultados},
                indent=1, ensure_ascii=False))  # incremental
            print(json.dumps(r, ensure_ascii=False), flush=True)

    if __name__ == "__main__":
        main()
