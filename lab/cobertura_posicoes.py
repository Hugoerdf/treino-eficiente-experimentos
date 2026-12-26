"""Cobertura de posicoes dentro do modulo — screening CPU (preparado
2026-12-25, NAO publicado, NAO treinado).

Hipotese nova (reformulacao, nao repeticao): todas as politicas ja
testadas mexeram em QUAL modulo amostrar (alfa fixo/movel/B-alfa,
F1 divida, dificuldade, estratificada, UCB, gradiente) ou na ORDEM
dos batches (anti-curriculo). Nenhuma mexeu em QUAIS BYTES dentro do
modulo: o offset foi sempre iid uniforme. Com alfa -0,5 os modulos
pequenos sao visitados muitas vezes e janelas iid de 128 bytes
sobrepoem-se fortemente — parte dos tokens de treino e repeticao
quase-exata de bytes ja vistos ha poucos passos. Cobertura sem
sobreposicao (permutacao de blocos nao sobrepostos por modulo, tipo
epoch) maximiza bytes-alvo novos por token com EXATAMENTE a mesma
exposicao por modulo.

Desenho pareado: sequencia de modulos pre-gerada por seed e
partilhada byte a byte entre bracos (P(m) prop. tamanho^-0,5, o
controlo forte do screening de amostragem), init emparelhada, ordem
rodada, seeds novas 5100-5111, 600 passos, batch 8, ctx 128, modelo
21,4M byte256, AdamW lr1e-3, corpus CPython congelado
(lab/exp0003.py). So o offset dentro do modulo muda:

  IID              offset uniforme iid (controlo = receita atual)
  BLOCO-RELOCADO   candidato: permutacao de blocos de 129 bytes sem
                   sobreposicao; cada epoca nova grelha deslocada
                   s em [0,128] e nova permutacao (cobertura sem
                   sobreposicao dentro da epoca, augmentation de
                   alinhamento entre epocas, cabeca/cauda rodam)
  BLOCO-FIXO       diagnostico/placebo: grelha desde 0 fixa, epocas
                   repetem janelas exatas. A avaliacao usa janelas
                   desde 0: se so este ganhar, e artefacto de
                   grelha/repeticao exata e nao promove
  PASSO-64         varredura deterministica com stride 64 (50% de
                   sobreposicao entre visitas consecutivas ao mesmo
                   modulo; offsets 0 depois 32). So diagnostico
                   dose-resposta, nunca promove sozinho (ordem de
                   ficheiro e confundidor declarado)

Suporte de offsets identico nos 4 bracos: inicio em [0, len-129]
(janela x=j..j+127, y=j+1..j+128). Modulos com len<129 excluidos
dos 4 bracos e renormalizados; preflight aborta se os bytes
excluidos passarem 2% do treino (fail-closed, sem mudanca silenciosa
de distribuicao).

Metrica primaria: tokens-ate-qualidade (passos interpolados ate
loss_val<=2,50 x batch x ctx) e tempo-ate-qualidade, checkpoints a
cada 50 passos avaliados em batch 32 FORA do relogio de treino
(tempo de treino inclui o overhead de amostragem; avaliacao e wall
registados a parte). Guardas: loss final e AUC loss-vs-passos.
Diagnosticos de mecanismo: janelas distintas, repeticoes exatas e
cobertura de bytes-alvo (uniao de intervalos) por braco.
"""
import argparse, copy, hashlib, json, math, os, random, time
from pathlib import Path

PASSOS, BATCH, CTX = 600, 8, 128
SEEDS = list(range(5100, 5112))
BRACOS = ["IID", "BLOCO-RELOCADO", "BLOCO-FIXO", "PASSO-64"]
# Correcao timeout 2h: um job por seed x grupo, sempre com o IID do
# mesmo job para tempo pareado comparavel (nunca tempo entre runners).
GRUPOS = {
    "primario": ["IID", "BLOCO-RELOCADO"],
    "placebo": ["IID", "BLOCO-FIXO"],
    "diagnostico": ["IID", "PASSO-64"],
}
JANELAS_VAL = 128  # subamostra fixa; avaliacao completa estourava 2h
LOTE_VAL = 32
ELEGIVEIS = ["BLOCO-RELOCADO"]  # FIXO/PASSO-64 so diagnostico
CONTROLO = "IID"
ALVO_LOSS = 2.50
ALVOS_SENSIBILIDADE = [2.55, 2.45]
CHECKPOINTS = list(range(50, PASSOS + 1, 50))
MAX_FRAC_EXCLUIDOS = 0.02


# ---------------------------------------------------------- politicas
def probabilidades_modulos(nomes, tamanhos):
    """Alfa -0,5 congelado: o controlo forte, nao a variavel."""
    w = [tamanhos[m] ** -0.5 for m in nomes]
    s = sum(w)
    return [x / s for x in w]


def sequencia_modulos(nomes, tamanhos, seed):
    """600x8 indices de modulo, pre-gerados e partilhados entre
    bracos: exposicao por modulo identica por construcao."""
    probs = probabilidades_modulos(nomes, tamanhos)
    cum, s = [], 0.0
    for p in probs:
        s += p
        cum.append(s)
    cum[-1] = 1.0
    rng = random.Random(seed + 610000)
    seq = []
    for _ in range(PASSOS):
        linha = []
        for _ in range(BATCH):
            u = rng.random()
            linha.append(next(k for k, c in enumerate(cum) if u <= c))
        seq.append(linha)
    return seq


def hash_sequencia(seq):
    return hashlib.sha256(json.dumps(seq).encode()).hexdigest()


def inicios_bloco(tamanho, deslocamento=0):
    """Inicios de blocos de CTX+1 sem sobreposicao dentro do suporte."""
    return list(range(deslocamento, tamanho - CTX, CTX + 1))


class PoliticaOffsets:
    """Offset dentro do modulo por braco; estado por modulo."""

    def __init__(self, braco, nomes, tamanhos, seed):
        assert braco in BRACOS, braco
        self.braco, self.nomes, self.seed = braco, nomes, seed
        self.tamanhos = [tamanhos[m] for m in nomes]
        self.rng_iid = random.Random(seed + 640000)
        self._fila = [[] for _ in nomes]      # permutacao corrente
        self._pos = [0] * len(nomes)
        self._epoca = [0] * len(nomes)
        self._ultimo = [None] * len(nomes)
        self._passo64 = [self._seq_passo64(t) for t in self.tamanhos]
        self.registos = [[] for _ in nomes]   # inicios servidos

    @staticmethod
    def _seq_passo64(tamanho):
        max_inicio = tamanho - CTX - 1
        seq = [s for off in (0, 32)
               for s in range(off, max_inicio + 1, 64)]
        return seq or [0]

    def _nova_epoca(self, i):
        # RELOCADO: grelha nova por epoca (augmentation entre epocas,
        # sem alinhamento com a grelha de avaliacao desde 0).
        # FIXO: grelha 0 sempre (placebo de grelha/repeticao exata).
        # O deslocamento tem de deixar pelo menos um bloco dentro do
        # suporte [0, tamanho-CTX-1]. Sortear sempre em [0,128]
        # esvaziava a fila em modulos pequenos (ex.: 129-255 bytes),
        # fazendo BLOCO-RELOCADO falhar e o primario ficar n=0.
        shift_max = min(CTX, self.tamanhos[i] - CTX - 1)
        shift = (random.Random(self.seed + 630000 + i * 100003
                               + self._epoca[i]).randrange(shift_max + 1)
                 if self.braco == "BLOCO-RELOCADO" else 0)
        fila = inicios_bloco(self.tamanhos[i], shift)
        assert fila, f"modulo {self.nomes[i]} sem blocos"
        random.Random(self.seed + 620000 + i * 100003
                      + self._epoca[i]).shuffle(fila)
        if len(fila) > 1 and fila[0] == self._ultimo[i]:
            fila[0], fila[1] = fila[1], fila[0]
        self._fila[i], self._pos[i] = fila, 0
        self._epoca[i] += 1

    def proximo(self, i):
        tamanho = self.tamanhos[i]
        if self.braco == "IID":
            inicio = self.rng_iid.randrange(tamanho - CTX)
        elif self.braco == "PASSO-64":
            seq = self._passo64[i]
            inicio = seq[self._pos[i] % len(seq)]
            self._pos[i] += 1
        else:  # BLOCO-RELOCADO / BLOCO-FIXO
            if self._pos[i] >= len(self._fila[i]):
                self._nova_epoca(i)
            inicio = self._fila[i][self._pos[i]]
            self._pos[i] += 1
        assert 0 <= inicio <= tamanho - CTX - 1, (inicio, tamanho)
        self._ultimo[i] = inicio
        self.registos[i].append(inicio)
        return inicio


def ordem_bracos(seed, bracos=None):
    bracos = list(bracos or BRACOS)
    r = seed % len(bracos)
    return bracos[r:] + bracos[:r]


# ---------------------------------------------------------- metricas
def ate_alvo(curva, alvo=ALVO_LOSS):
    """Passos/tempo interpolados ate loss<=alvo. Censura declarada:
    esquerda = ja abaixo no 1o checkpoint (limite superior);
    direita = nunca alcanca (None, nunca razao inventada)."""
    anterior = None
    for ponto in curva:
        if ponto["loss_val"] <= alvo:
            if anterior is None:
                return {"passos": float(ponto["passo"]),
                        "tempo_s": float(ponto["tempo_treino_s"]),
                        "censura": "esquerda"}
            f = ((anterior["loss_val"] - alvo)
                 / (anterior["loss_val"] - ponto["loss_val"]))
            return {"passos": anterior["passo"]
                    + f * (ponto["passo"] - anterior["passo"]),
                    "tempo_s": anterior["tempo_treino_s"]
                    + f * (ponto["tempo_treino_s"]
                           - anterior["tempo_treino_s"]),
                    "censura": None}
        anterior = ponto
    return {"passos": None, "tempo_s": None, "censura": "direita"}


def auc_loss(curva):
    """AUC media loss vs passos (trapezio normalizado)."""
    area = 0.0
    for a, b in zip(curva, curva[1:]):
        area += (b["passo"] - a["passo"]) * (a["loss_val"]
                                             + b["loss_val"]) / 2
    return area / (curva[-1]["passo"] - curva[0]["passo"])


def diagnostico_cobertura(registos, tamanhos_lista):
    """Janelas distintas/repetidas e fracao de bytes-alvo cobertos
    (uniao dos intervalos [j+1, j+CTX+1) por modulo)."""
    total = distintas = cobertos = 0
    for inicios, tamanho in zip(registos, tamanhos_lista):
        total += len(inicios)
        distintas += len(set(inicios))
        intervalos = sorted((j + 1, j + CTX + 1) for j in inicios)
        ini = fim = None
        for a, b in intervalos:
            if ini is None:
                ini, fim = a, b
            elif a <= fim:
                fim = max(fim, b)
            else:
                cobertos += fim - ini
                ini, fim = a, b
        if ini is not None:
            cobertos += fim - ini
    return {"janelas": total, "janelas_distintas": distintas,
            "repeticoes_exatas": total - distintas,
            "cobertura_bytes_alvo": round(
                cobertos / sum(tamanhos_lista), 6)}


# ---------------------------------------------------------- manifesto
def inventario(modulos_treino):
    nomes_todos = sorted(modulos_treino)
    tamanhos_todos = {m: len(modulos_treino[m]) for m in nomes_todos}
    nomes = [m for m in nomes_todos if tamanhos_todos[m] >= CTX + 1]
    excluidos = [m for m in nomes_todos if m not in set(nomes)]
    tamanhos = {m: tamanhos_todos[m] for m in nomes}
    bytes_total = sum(tamanhos_todos.values())
    frac_excl = (sum(tamanhos_todos[m] for m in excluidos)
                 / bytes_total) if bytes_total else 0.0
    return nomes, tamanhos, excluidos, frac_excl


def manifesto(corpus, inv):
    nomes, tamanhos, excluidos, frac_excl = inv
    man = {"corpus_hash": corpus["hash_global"], "modulos": nomes,
           "tamanhos": tamanhos, "excluidos_curto": excluidos,
           "frac_bytes_excluidos": round(frac_excl, 6),
           "n_blocos": {m: len(inicios_bloco(tamanhos[m]))
                        for m in nomes},
           "bracos": BRACOS, "grupos": GRUPOS, "seeds": SEEDS,
           "janelas_val": JANELAS_VAL, "lote_val": LOTE_VAL,
           "alvo_loss": ALVO_LOSS,
           "checkpoints": CHECKPOINTS,
           "formula": "P(m) prop. tamanho^-0,5 partilhada; so offset "
                      "muda (IID vs blocos sem sobreposicao)"}
    man["hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()).hexdigest()
    return man


def _validar_inventario(inv):
    nomes, tamanhos, excluidos, frac_excl = inv
    assert nomes, "sem modulos elegiveis"
    assert frac_excl <= MAX_FRAC_EXCLUIDOS, (
        f"bytes excluidos {frac_excl:.4f} > {MAX_FRAC_EXCLUIDOS}: "
        "distribuicao mudaria demais, redesenhar antes de lancar")


def preflight():
    import exp0003 as base
    _, _, corpus, modulos = base.carregar_corpus()
    inv = inventario(modulos["treino"])
    _validar_inventario(inv)
    man = manifesto(corpus, inv)
    # Smoke puro (sem torch) de todas as politicas em todos os
    # modulos: apanha filas vazias/suporte invalido antes da matriz.
    for braco in BRACOS:
        politica = PoliticaOffsets(braco, inv[0], inv[1], SEEDS[0])
        for i, tamanho in enumerate(politica.tamanhos):
            inicio = politica.proximo(i)
            assert 0 <= inicio <= tamanho - CTX - 1, (
                braco, inv[0][i], inicio, tamanho)
    Path("cobertura-posicoes-manifesto.json").write_text(
        json.dumps(man, indent=1))
    print(f"PREFLIGHT modulos={len(inv[0])} excluidos={len(inv[2])} "
          f"frac_excl={inv[3]:.4f} hash={man['hash'][:16]}", flush=True)


# ---------------------------------------------------------- treino
def janelas_validacao(modulos_val):
    """128 janelas deterministicas, uniformemente espacadas na lista
    original (nao sobrepostas desde 0, mesma grelha de avaliacao).
    A avaliacao completa a cada checkpoint era o custo dominante e
    estourava o timeout de 2h; a subamostra e identica entre bracos,
    checkpoints e seeds, logo a comparacao continua pareada."""
    todas = []
    for m in sorted(modulos_val):
        dados = modulos_val[m]
        for ini in range(0, len(dados) - CTX - 1, CTX):
            todas.append((dados[ini:ini + CTX],
                          dados[ini + 1:ini + CTX + 1]))
    assert len(todas) >= JANELAS_VAL, len(todas)
    idx = [round(i * (len(todas) - 1) / (JANELAS_VAL - 1))
           for i in range(JANELAS_VAL)]
    assert len(set(idx)) == JANELAS_VAL
    return [todas[i] for i in idx]


def _avaliar(modelo, janelas):
    """Loss byte nas janelas fixas, fora do relogio de treino."""
    import torch
    import torch.nn.functional as F
    modelo.eval()
    soma, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(janelas), LOTE_VAL):
            lote = janelas[i:i + LOTE_VAL]
            x = torch.stack([j[0] for j in lote])
            y = torch.stack([j[1] for j in lote])
            soma += F.cross_entropy(modelo(x).view(-1, 256), y.view(-1),
                                    reduction="sum").item()
            n += y.numel()
    modelo.train()
    return soma / n


def treinar(braco, seed, modulos, estado, inv, seq, janelas_val):
    import torch
    import torch.nn.functional as F
    import exp0003 as base
    nomes, tamanhos, _, _ = inv
    modelo = base.Transformer(384, 12, 6, CTX)
    modelo.load_state_dict(copy.deepcopy(estado))
    params = list(modelo.parameters())
    opt = torch.optim.AdamW(
        [{"params": [p for p in params if p.dim() >= 2],
          "weight_decay": 0.1},
         {"params": [p for p in params if p.dim() < 2],
          "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95))
    politica = PoliticaOffsets(braco, nomes, tamanhos, seed)
    curva, tempo_treino, tempo_avaliacao = [], 0.0, 0.0
    t_wall0 = time.perf_counter()
    for passo in range(1, PASSOS + 1):
        t0 = time.perf_counter()  # amostragem dentro do relogio
        xs, ys = [], []
        for i in seq[passo - 1]:
            dados = modulos["treino"][nomes[i]]
            j = politica.proximo(i)
            xs.append(dados[j:j + CTX])
            ys.append(dados[j + 1:j + CTX + 1])
        x, y = torch.stack(xs), torch.stack(ys)
        loss = F.cross_entropy(modelo(x).view(-1, 256), y.view(-1))
        assert math.isfinite(loss.item()), f"loss nao finita {braco}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        tempo_treino += time.perf_counter() - t0
        if passo in CHECKPOINTS:
            t_av = time.perf_counter()
            loss_val = _avaliar(modelo, janelas_val)
            tempo_avaliacao += time.perf_counter() - t_av
            curva.append({"passo": passo,
                          "tempo_treino_s": round(tempo_treino, 2),
                          "loss_val": round(loss_val, 5)})
    alvo = ate_alvo(curva)
    return {"condicao": braco, "seed": seed,
            "elegivel": braco in ELEGIVEIS,
            "loss_validacao_final": curva[-1]["loss_val"],
            "auc_loss": round(auc_loss(curva), 5),
            "tokens_ate_alvo": (round(alvo["passos"] * BATCH * CTX, 1)
                                if alvo["passos"] else None),
            "tempo_ate_alvo_s": (round(alvo["tempo_s"], 2)
                                 if alvo["tempo_s"] else None),
            "censura_alvo": alvo["censura"],
            "sensibilidade": {
                str(a): ate_alvo(curva, a)["passos"]
                for a in ALVOS_SENSIBILIDADE},
            "tempo_treino_s": round(tempo_treino, 2),
            "tempo_avaliacao_s": round(tempo_avaliacao, 2),
            "tempo_wall_s": round(time.perf_counter() - t_wall0, 2),
            "sequencia_modulos_hash": hash_sequencia(seq),
            "cobertura": diagnostico_cobertura(
                politica.registos, politica.tamanhos),
            "curva": curva}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--manifesto",
                    default="cobertura-posicoes-manifesto.json")
    args = ap.parse_args()
    if args.preflight:
        preflight()
        return
    import torch
    import exp0003 as base
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "5100"))
    assert seed in SEEDS, f"seed {seed} fora de 5100-5111"
    grupo = os.environ.get("GRUPO", "primario")
    assert grupo in GRUPOS, f"grupo {grupo} fora de {list(GRUPOS)}"
    _, _, corpus, modulos = base.carregar_corpus()
    inv = inventario(modulos["treino"])
    _validar_inventario(inv)
    man = json.loads(Path(args.manifesto).read_text())
    assert man == manifesto(corpus, inv), "manifesto diverge"
    nomes, tamanhos, _, _ = inv
    seq = sequencia_modulos(nomes, tamanhos, seed)
    torch.manual_seed(seed)
    m0 = base.Transformer(384, 12, 6, CTX)
    assert sum(p.numel() for p in m0.parameters()) == 21_441_792
    estado = copy.deepcopy(m0.state_dict())
    ordem = ordem_bracos(seed, GRUPOS[grupo])
    janelas_val = janelas_validacao(modulos["validacao"])
    res = []
    for braco in ordem:
        try:
            res.append(treinar(braco, seed, modulos, estado, inv, seq,
                               janelas_val))
        except Exception as e:  # erro num braco nao apaga os outros
            res.append({"condicao": braco, "seed": seed,
                        "elegivel": braco in ELEGIVEIS,
                        "erro": f"{type(e).__name__}: {e}"})
    hashes = {r["sequencia_modulos_hash"] for r in res
              if "sequencia_modulos_hash" in r}
    assert len(hashes) <= 1, "sequencia de modulos divergiu entre bracos"
    res.sort(key=lambda r: BRACOS.index(r["condicao"]))
    Path("cobertura_posicoes.json").write_text(json.dumps(
        {"experimento": "COBERTURA-POSICOES-SCREENING", "seed": seed,
         "grupo": grupo,
         "ordem": ordem, "corpus_hash": corpus["hash_global"],
         "manifesto_hash": man["hash"], "resultados": res}, indent=1))
    for r in res:
        print(f"COND {r['condicao']} seed={seed} "
              + (f"ERRO {r['erro']}" if "erro" in r else
                 f"loss={r['loss_validacao_final']} "
                 f"tokens_ate_alvo={r['tokens_ate_alvo']} "
                 f"tempo_treino={r['tempo_treino_s']}"), flush=True)


if __name__ == "__main__":
    main()
