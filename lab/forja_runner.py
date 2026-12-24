#!/usr/bin/env python3
"""FORJA passo completo vs PyTorch autocast BF16 — mesmo runner (2026-12-24).

Prova decisiva em falta no inventário v10.0: FORJA (binário C++ standalone,
dispatch calibrado) contra autocast BF16 do PyTorch, mesma forma
(d=384, L=12, H=6, FF=1536, batch8 x ctx128 = M1024, vocab256), mesmo job,
2 threads, dados sintéticos idênticos em espírito (padrão tok->tok+1).
Mede tempo/passo completo (fwd+bwd+AdamW+clip), não loss de corpus:
qualidade já tem gradchecks + sanidade; aqui decide-se velocidade do passo.

Gates (DESENHO 2026-12-20): speedup >=1,25 promove; <1,05 mata integração
nesta forma; entre = inconclusivo. Sem torch (local): --sem-torch só FORJA.
"""
import argparse, json, os, re, statistics, subprocess, sys, time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
_DIR_FORJA = RAIZ / "forja" if (RAIZ / "forja").exists() else RAIZ.parent / "forja"
FONTES = [_DIR_FORJA / "forja_treino.cpp", _DIR_FORJA / "forja_kernels.hpp"]


def veredito(speedup):
    if speedup is None:
        return "sem_comparacao"
    if speedup >= 1.25:
        return "promove_forja_passo"
    if speedup < 1.05:
        return "mata_integracao_nesta_forma"
    return "inconclusivo"


def compilar(destino):
    cmd = ["g++", "-O3", "-march=x86-64-v2", "-fopenmp",
           str(FONTES[0]), "-o", str(destino)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def correr(binario, modo, env_extra, timeout=900, permitir_falha=False):
    env = dict(os.environ, OMP_NUM_THREADS="2", **env_extra)
    t0 = time.time()
    p = subprocess.run([str(binario), modo], env=env, capture_output=True,
                       text=True, timeout=timeout)
    print(p.stdout)
    if p.returncode != 0 and not permitir_falha:
        print(p.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"forja {modo} falhou rc={p.returncode}")
    return p.stdout, time.time() - t0


def mediana_passo(saida):
    m = re.search(r"MEDIANA passo=([0-9.]+)s", saida)
    return float(m.group(1)) if m else None


def bench_autocast(passos, warmup):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_num_threads(2)
    torch.manual_seed(42)
    D, L, H, FF, T, B, V = 384, 12, 6, 1536, 128, 8, 256

    class Bloco(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.qkv = nn.Linear(D, 3 * D, bias=False)
            self.wo = nn.Linear(D, D, bias=False)
            self.up = nn.Linear(D, FF, bias=False)
            self.down = nn.Linear(FF, D, bias=False)

        def forward(self, x):
            h = self.ln1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q, k, v = [t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v)]
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.wo(a.transpose(1, 2).reshape(B, T, D))
            return x + self.down(F.gelu(self.up(self.ln2(x)), approximate="tanh"))

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb, self.pos = nn.Embedding(V, D), nn.Embedding(T, D)
            self.blocos = nn.ModuleList(Bloco() for _ in range(L))
            self.lnf = nn.LayerNorm(D)
            self.head = nn.Linear(D, V, bias=False)

        def forward(self, tok):
            x = self.emb(tok) + self.pos(torch.arange(T))
            for b in self.blocos:
                x = b(x)
            return self.head(self.lnf(x))

    modelo = Modelo()
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, betas=(0.9, 0.95),
                            weight_decay=0.1)
    tok = (torch.arange(B * T) * 7 + 3) % V
    tok, alvo = tok.view(B, T), ((tok + 1) % V).view(B, T)
    tempos, perdas = [], []
    for passo in range(warmup + passos):
        t0 = time.time()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = F.cross_entropy(modelo(tok).view(-1, V), alvo.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if passo >= warmup:
            tempos.append(time.time() - t0)
            perdas.append(loss.item())
    return {"mediana_s": statistics.median(tempos), "tempos": tempos,
            "loss_primeiro": perdas[0], "loss_ultimo": perdas[-1],
            "params": sum(p.numel() for p in modelo.parameters()),
            "torch": torch.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passos", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeticoes", type=int, default=2)
    ap.add_argument("--sem-torch", action="store_true")
    ap.add_argument("--saida", default="resumo_forja_runner.json")
    a = ap.parse_args()
    for f in FONTES:
        if not f.exists():
            raise SystemExit(f"fonte em falta: {f}")
    binario = RAIZ / "forja_treino_bin"
    compilar(binario)
    # FD do gradcheck MoE exige FP32 (BF16 quantiza a diferenca finita)
    # gradcheck completo inclui MoE: router FD falha conhecido (aux/topk),
    # fora do caminho denso medido. Gate = LN+atencao+dW; MoE registado.
    saida_gc, _ = correr(binario, "gradcheck", {"FORJA_FORCE": "fp32"},
                         permitir_falha=True)
    gradcheck_ok = all(x in saida_gc for x in
                       ("gradcheck LN dx", "gradcheck attn dQKV",
                        "gradcheck dW comb vs base")) and \
        saida_gc.count(" OK") >= 3
    moe_gradcheck_ok = "gradcheck MoE top2" in saida_gc and \
        "FALHA" not in saida_gc.split("gradcheck MoE top2")[1].splitlines()[0]
    saida_tr, _ = correr(binario, "treinar", {"FORJA_PASSOS": "60"})
    perdas = [float(x) for x in re.findall(r"loss=([0-9.]+)", saida_tr)]
    sanidade_ok = bool(perdas) and perdas[-1] < perdas[0] * 0.1
    # FORJA bench L12: warmup embutido via passos extra, mediana de todas;
    # repetições alternadas com autocast para diluir deriva térmica/ruído.
    forja_meds, auto = [], None
    for rep in range(a.repeticoes):
        s, _ = correr(binario, "bench",
                      {"FORJA_L": "12", "FORJA_PASSOS": str(a.warmup + a.passos)})
        forja_meds.append(mediana_passo(s))
        if not a.sem_torch:
            r = bench_autocast(a.passos, a.warmup)
            print(f"autocast rep{rep}: mediana={r['mediana_s']:.3f}s "
                  f"loss {r['loss_primeiro']:.4f}->{r['loss_ultimo']:.4f} "
                  f"params={r['params']/1e6:.2f}M torch={r['torch']}", flush=True)
            auto = r if auto is None else auto
            auto.setdefault("medianas", []).append(r["mediana_s"])
    forja_med = statistics.median(forja_meds)
    auto_med = statistics.median(auto["medianas"]) if auto else None
    speedup = (auto_med / forja_med) if auto_med and forja_med else None
    resumo = {"gradcheck_ok": gradcheck_ok, "moe_gradcheck_ok": moe_gradcheck_ok, "sanidade_ok": sanidade_ok,
              "forja_mediana_s": forja_med, "forja_medianas": forja_meds,
              "autocast_mediana_s": auto_med,
              "autocast_medianas": auto["medianas"] if auto else None,
              "speedup_autocast_sobre_forja": speedup,
              "veredito": veredito(speedup) if gradcheck_ok and sanidade_ok
              else "falha_correcao",
              "passos": a.passos, "warmup": a.warmup, "threads": 2}
    Path(a.saida).write_text(json.dumps(resumo, indent=2))
    print(json.dumps(resumo, indent=2))


if __name__ == "__main__":
    main()
