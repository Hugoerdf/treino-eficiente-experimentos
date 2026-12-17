"""EXP-0001-BASELINE-ADAMW — Fase 1+2 do laboratorio Treino Eficiente.

Transformer denso de referencia (~10M parametros), treinado do zero
(inicializacao aleatoria, nenhum peso pre-treinado), com AdamW.
E a linha de base cientifica: toda tecnica futura (dados, otimizadores,
memoria, esparsidade) tem de bater ESTE resultado com o mesmo orcamento,
mudando uma variavel de cada vez.

Decisoes de reproduzibilidade (sem downloads, sem custos):
- Tokenizador byte-level proprio: vocabulario = 256 bytes. Simples,
  auditavel e identico em qualquer maquina. BPE 32K entra depois, como
  variavel propria, nunca misturado com outra mudanca.
- Corpus: codigo-fonte .py da biblioteca padrao do Python do proprio
  ambiente, ordenado por caminho, com hash SHA-256 registado. Treino e
  validacao separados por ficheiro (1 em cada 10 vai para validacao).
  E texto real e estruturado, com licenca conhecida (PSF), e nao exige
  rede. FineWeb2/CulturaX entram numa fase posterior de dados.
- Seed fixa, config completa e versoes gravadas no resultado.

Metrica principal (regra do projeto): tempo e FLOPs ate atingir a mesma
loss de validacao. Tokens/s sozinho nao prova nada.

Uso:
  python lab/baseline_adamw.py            # baseline completa (~10M)
  python lab/baseline_adamw.py --rapido   # smoke de segundos p/ testar
"""
import argparse, csv, hashlib, json, math, os, platform, resource
import sysconfig, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- dados
# EXP-0002R: corpus imutavel. Fonte unica: CPython oficial, commit fixo.
# Manifesto com SHA-256 por ficheiro + hash global; divergencia aborta.
# Separacao treino/validacao/teste por grupo de modulo (hash do modulo).
CPYTHON_COMMIT = "f6650f9ad73359051f3e558c2431a109bc016664"  # tag v3.12.3
HASH_GLOBAL_ESPERADO = "18b4215d8a0cc490c3da17aad1346bfc5b9a0d41d41fb321e3b8bde7a23b772d"
URL = f"https://codeload.github.com/python/cpython/tar.gz/{CPYTHON_COMMIT}"

def carregar_corpus():
    import io, tarfile, urllib.request
    bruto = urllib.request.urlopen(URL, timeout=120).read()
    tf = tarfile.open(fileobj=io.BytesIO(bruto))
    ficheiros = []
    for m in tf.getmembers():
        partes = m.name.split("/")
        if len(partes) > 2 and partes[1] == "Lib" and m.name.endswith(".py") and m.isfile():
            rel = "/".join(partes[2:])
            if rel.startswith(("test/", "idlelib/", "turtledemo/")) or "/test" in rel:
                continue
            ficheiros.append((rel, tf.extractfile(m).read()))
    ficheiros.sort()
    manifesto, h = [], hashlib.sha256()
    conjuntos = {"treino": bytearray(), "validacao": bytearray(), "teste": bytearray()}
    por_modulo = {"treino": {}, "validacao": {}}
    for rel, dados in ficheiros:
        fh = hashlib.sha256(dados).hexdigest()
        h.update(rel.encode()); h.update(bytes.fromhex(fh))
        modulo = rel.split("/")[0].replace(".py", "")
        balde = int(hashlib.sha256(modulo.encode()).hexdigest(), 16) % 10
        conjunto = "validacao" if balde == 8 else "teste" if balde == 9 else "treino"
        conjuntos[conjunto].extend(dados)
        if conjunto in por_modulo:
            por_modulo[conjunto].setdefault(modulo, bytearray()).extend(dados)
        manifesto.append({"ficheiro": rel, "modulo": modulo, "bytes": len(dados),
                          "sha256": fh, "conjunto": conjunto})
    hash_global = h.hexdigest()
    assert hash_global == HASH_GLOBAL_ESPERADO, \
        f"CORPUS DIVERGIU: {hash_global} != {HASH_GLOBAL_ESPERADO}"
    Path("corpus-manifesto.json").write_text(json.dumps(
        {"fonte": "python/cpython", "commit": CPYTHON_COMMIT, "tag": "v3.12.3",
         "licenca": "PSF-2.0", "hash_global": hash_global,
         "ficheiros": manifesto}, indent=1, ensure_ascii=False))
    info = {"ficheiros": len(ficheiros), "commit": CPYTHON_COMMIT,
            "hash_global": hash_global,
            "bytes_treino": len(conjuntos["treino"]),
            "bytes_validacao": len(conjuntos["validacao"]),
            "bytes_teste": len(conjuntos["teste"])}
    modulos = {c: {m: torch.frombuffer(b, dtype=torch.uint8).long()
                   for m, b in d.items() if len(b) > 200}
               for c, d in por_modulo.items()}
    return (torch.frombuffer(conjuntos["treino"], dtype=torch.uint8).long(),
            torch.frombuffer(conjuntos["validacao"], dtype=torch.uint8).long(),
            info, modulos)


def lote(dados, batch, ctx, gerador):
    idx = torch.randint(len(dados) - ctx - 1, (batch,), generator=gerador)
    x = torch.stack([dados[i:i + ctx] for i in idx])
    y = torch.stack([dados[i + 1:i + ctx + 1] for i in idx])
    return x, y


CONTAGENS = {}
def lote_modulos(modulos, alfa, batch, ctx, gerador):
    nomes = sorted(modulos)
    pesos = torch.tensor([len(modulos[m]) ** alfa for m in nomes], dtype=torch.double)
    probs = pesos / pesos.sum()
    escolhidos = torch.multinomial(probs, batch, replacement=True, generator=gerador)
    xs, ys = [], []
    for i in escolhidos.tolist():
        m = nomes[i]; dados = modulos[m]
        CONTAGENS[m] = CONTAGENS.get(m, 0) + 1
        j = int(torch.randint(len(dados) - ctx - 1, (1,), generator=gerador))
        xs.append(dados[j:j + ctx]); ys.append(dados[j + 1:j + ctx + 1])
    return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def avaliar_por_modulo(modelo, modulos, batch, ctx):
    modelo.eval(); losses = {}
    for m, dados in sorted(modulos.items()):
        if len(dados) <= ctx + 1: continue
        g = torch.Generator().manual_seed(1234)
        vals = []
        for _ in range(4):
            x, y = lote(dados, batch, ctx, g)
            vals.append(F.cross_entropy(modelo(x).view(-1, 256), y.view(-1)).item())
        losses[m] = sum(vals) / len(vals)
    modelo.train()
    ordenadas = sorted(losses.values())
    return {"loss_por_modulo": losses,
            "media_nao_ponderada_modulos": sum(ordenadas) / len(ordenadas),
            "p90_modulos": ordenadas[min(len(ordenadas) - 1, int(0.9 * len(ordenadas)))]}


# ---------------------------------------------------------------- modelo
class Bloco(nn.Module):
    def __init__(self, d, cabecas):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.atn = nn.MultiheadAttention(d, cabecas, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))

    def forward(self, x, mascara):
        h = self.ln1(x)
        x = x + self.atn(h, h, h, attn_mask=mascara, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self, d=384, camadas=6, cabecas=6, ctx=128, vocab=256):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocos = nn.ModuleList(Bloco(d, cabecas) for _ in range(camadas))
        self.ln_f = nn.LayerNorm(d)
        self.saida = nn.Linear(d, vocab, bias=False)
        self.saida.weight = self.emb.weight  # pesos amarrados
        self.apply(self._iniciar)

    @staticmethod
    def _iniciar(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        T = x.size(1)
        mascara = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = self.emb(x) + self.pos(torch.arange(T))
        for bloco in self.blocos:
            h = bloco(h, mascara)
        return self.saida(self.ln_f(h))


@torch.no_grad()
def avaliar(modelo, dados, batch, ctx, lotes=16):
    modelo.eval()
    gerador = torch.Generator().manual_seed(1234)  # janelas fixas
    perdas = []
    for _ in range(lotes):
        x, y = lote(dados, batch, ctx, gerador)
        perdas.append(F.cross_entropy(
            modelo(x).view(-1, 256), y.view(-1)).item())
    modelo.train()
    return sum(perdas) / len(perdas)


# ---------------------------------------------------------------- treino
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true",
                    help="smoke pequeno, so para provar que corre")
    ap.add_argument("--passos", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alfa", type=float, default=1.0)
    args = ap.parse_args()

    cfg = (dict(d=128, camadas=2, cabecas=4, ctx=64, batch=4, passos=8,
                lr=3e-3, warmup=2, avaliar_cada=4)
           if args.rapido else
           dict(d=384, camadas=6, cabecas=6, ctx=128, batch=8, passos=300,
                lr=3e-3, warmup=20, avaliar_cada=25))
    if args.passos:
        cfg["passos"] = args.passos

    torch.manual_seed(args.seed)
    gerador = torch.Generator().manual_seed(args.seed + 100000)  # amostragem separada da inicializacao
    treino, validacao, corpus, modulos = carregar_corpus()
    modelo = Transformer(cfg["d"], cfg["camadas"], cfg["cabecas"], cfg["ctx"])
    n_param = sum(p.numel() for p in modelo.parameters())

    com_decay = [p for n, p in modelo.named_parameters() if p.dim() >= 2]
    sem_decay = [p for n, p in modelo.named_parameters() if p.dim() < 2]
    otimizador = torch.optim.AdamW(
        [{"params": com_decay, "weight_decay": 0.1},
         {"params": sem_decay, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8)

    def lr_no_passo(passo):
        if passo < cfg["warmup"]:
            return cfg["lr"] * (passo + 1) / cfg["warmup"]
        progresso = (passo - cfg["warmup"]) / max(1, cfg["passos"] - cfg["warmup"])
        return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progresso)))

    print(f"EXP-0003 alfa{args.alfa} seed{args.seed} parametros={n_param:,} "
          f"corpus={corpus['bytes_treino']/1e6:.1f}MB treino / "
          f"{corpus['bytes_validacao']/1e6:.1f}MB validacao", flush=True)
    curva, t0 = [], time.time()
    val_inicial = avaliar(modelo, validacao, cfg["batch"], cfg["ctx"])
    curva.append({"passo": 0, "tokens": 0, "segundos": 0.0,
                  "loss_treino": None, "loss_validacao": round(val_inicial, 4)})
    print(f"passo 0  val {val_inicial:.4f} (aleatorio seria ln256=5.545)",
          flush=True)

    for passo in range(1, cfg["passos"] + 1):
        for grupo in otimizador.param_groups:
            grupo["lr"] = lr_no_passo(passo - 1)
        x, y = lote_modulos(modulos["treino"], args.alfa, cfg["batch"], cfg["ctx"], gerador)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        otimizador.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        otimizador.step()
        if passo % cfg["avaliar_cada"] == 0 or passo == cfg["passos"]:
            val = avaliar(modelo, validacao, cfg["batch"], cfg["ctx"])
            tokens = passo * cfg["batch"] * cfg["ctx"]
            curva.append({"passo": passo, "tokens": tokens,
                          "segundos": round(time.time() - t0, 1),
                          "loss_treino": round(loss.item(), 4),
                          "loss_validacao": round(val, 4)})
            print(f"passo {passo}/{cfg['passos']} treino {loss.item():.4f} "
                  f"val {val:.4f} {time.time()-t0:.0f}s", flush=True)

    dt = time.time() - t0
    tokens = cfg["passos"] * cfg["batch"] * cfg["ctx"]
    resultado = {
        "experimento": "EXP-0003-AMOSTRAGEM-TEMPERADA-MODULO", "alfa": args.alfa,
        "modo": "rapido" if args.rapido else "baseline",
        "config": {**cfg, "seed": args.seed, "alfa": args.alfa, "vocab": 256,
                   "otimizador": "AdamW betas(0.9,0.95) wd0.1 clip1.0"},
        "parametros": n_param, "corpus": corpus,
        "tokens_treinados": tokens, "tempo_s": round(dt, 1),
        "tokens_por_s": round(tokens / dt),
        "flops_aprox_6ND": float(6 * n_param * tokens),
        "loss_validacao_inicial": curva[0]["loss_validacao"],
        "loss_validacao_final": curva[-1]["loss_validacao"],
        "bits_por_byte_final": round(curva[-1]["loss_validacao"] / math.log(2), 4),
        "ram_maxima_mb": round(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss / 1024),
        "amostras_por_modulo_treino": CONTAGENS,
        **avaliar_por_modulo(modelo, modulos["validacao"], cfg["batch"], cfg["ctx"]),
        "ambiente": {"python": platform.python_version(),
                     "torch": torch.__version__,
                     "threads": torch.get_num_threads(),
                     "nucleos": os.cpu_count()},
        "curva": curva,
    }
    Path(f"exp0003-alfa{args.alfa}-seed{args.seed}.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False))
    with open(f"exp0003-alfa{args.alfa}-seed{args.seed}-curva.csv", "w", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(curva[0]))
        escritor.writeheader(); escritor.writerows(curva)
    if not args.rapido:
        torch.save({"config": cfg, "estado": modelo.state_dict()},
                   f"exp0003-alfa{args.alfa}-seed{args.seed}-checkpoint.pt")
    print(json.dumps({k: resultado[k] for k in
                      ("parametros", "tokens_treinados", "tempo_s",
                       "tokens_por_s", "loss_validacao_inicial",
                       "loss_validacao_final", "bits_por_byte_final",
                       "ram_maxima_mb")}, indent=2))
    assert resultado["loss_validacao_final"] < resultado["loss_validacao_inicial"], \
        "a baseline nao aprendeu: nao declarar sucesso"
    print(f"OK: EXP-0003 alfa{args.alfa} seed{args.seed} aprendeu e mediu, corpus verificado.")


if __name__ == "__main__":
    main()
