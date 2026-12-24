"""BLT-lite patch4 (preparado 2026-12-20, nao lancado).

Pergunta: um backbone latente sobre 32 patches de 4 bytes (BLT-lite,
inspirado no Byte Latent Transformer) ve os mesmos 128 bytes com
loss/byte competitiva e muito menos compute que byte128 e BPE4096
iso-bytes?

Desenho (FREEZE.md):
- 4 bracos mesmo job/runner, ordem rodada, seeds 1400-1411, 600 passos,
  batch 8, FP32, alfa 0,1, AdamW lr 1e-3 constante betas 0,9/0,95,
  wd 0,1/0, clip 1,0. Uma variavel de cada vez.
- byte128: controlo 21.441.792 params (d384, 12 camadas, ctx128).
- bpe4096: referencia iso-bytes (ctx do manifesto selado, esperado 38);
  merges treinados SO no treino via lab/bpe.py, preflight sela hash.
- blt4: encoder local d192 L2 por patch (4 bytes causais) -> projecao
  192->384 -> backbone d384 L11 sobre 32 posicoes -> decoder local
  d192 L2 (self-attn so dentro do patch + cross-attn ao latente).
  21.980.416 params (+2,51% vs byte, declarado), ~3,2x menos MACs
  forward que byte128, MACs semelhantes ao BPE4096 iso-bytes.
- blt4-sem-latente: ablacao diagnostica (cross-attn so ao token nulo),
  nunca finalista; isola a contribuicao do backbone.
- Causalidade sem fuga: a posicao decoder t (preve byte t+1, conhece
  bytes <=t) so ve patches completos p com 4p+3 <= t, mais token nulo
  sempre visivel. Self-attn do decoder so dentro do proprio patch:
  contexto longo so pode vir do latente.
- Mesmas janelas de bytes (modulo, offset) pre-geradas por seed para
  byte128/blt4/ablacao; BPE partilha a sequencia de modulos.
- Metrica primaria: loss validacao por BYTE (nats/byte), janelas
  deterministicas nao sobrepostas; curva cada 100 passos p/ tempo ate
  2,60 nats/byte (interpolacao linear; nao atingir = censurado).
"""
import hashlib, json, math, os, time
from pathlib import Path

ALFA, LR, PASSOS, BATCH = 0.1, 1e-3, 600, 8
SEEDS = list(range(1400, 1412))
PATCH, N_PATCHES, CTX_BYTES = 4, 32, 128
D, CAMADAS_BYTE = 384, 12
D_LOCAL, L_ENC, L_DEC, L_BACKBONE = 192, 2, 2, 11
ALVO_NATS_BYTE = 2.60
BRACOS = ["byte128", "bpe4096", "blt4", "blt4-sem-latente"]


# ------------------------------------------------------- funcoes puras
def patches_visiveis(t, patch=PATCH):
    """Patches completos visiveis na posicao decoder t (conhece <=t).

    Patch p cobre bytes 4p..4p+3; visivel sse 4p+3 <= t. Sem isto o
    latente do proprio patch vazava bytes futuros dentro do patch.
    """
    assert 0 <= t < CTX_BYTES
    return [p for p in range(N_PATCHES) if patch * p + patch - 1 <= t]


def mesmo_patch(t, s, patch=PATCH):
    """Self-attn do decoder: s visivel de t sse mesmo patch e s <= t."""
    return s <= t and s // patch == t // patch


def dividir_patches(janela, patch=PATCH):
    assert len(janela) % patch == 0
    return [janela[i:i + patch] for i in range(0, len(janela), patch)]


def _params_bloco(d, mult=4):
    attn = 4 * d * d + 4 * d
    mlp = 2 * mult * d * d + mult * d + d
    return attn + mlp + 4 * d


def params_byte128():
    return 256 * D + CTX_BYTES * D + CAMADAS_BYTE * _params_bloco(D) + 2 * D


def params_blt4():
    enc = L_ENC * _params_bloco(D_LOCAL)
    cross = (D_LOCAL * D_LOCAL + D_LOCAL
             + 2 * (D * D_LOCAL + D_LOCAL)
             + D_LOCAL * D_LOCAL + D_LOCAL)
    dec_bloco = (4 * D_LOCAL * D_LOCAL + 4 * D_LOCAL) + cross \
        + (2 * 4 * D_LOCAL * D_LOCAL + 4 * D_LOCAL + D_LOCAL) + 6 * D_LOCAL
    dec = L_DEC * dec_bloco
    emb = 2 * 256 * D_LOCAL + 2 * PATCH * D_LOCAL
    proj = D_LOCAL * D + D
    # cauda: pos_bb + token nulo + ln_f + ln_dec (2*D_LOCAL; faltava
    # este termo, -384 params, e o assert rebentava so apos treinar
    # byte/bpe nas seeds em que o BLT nao era o primeiro braco)
    return (L_BACKBONE * _params_bloco(D) + enc + dec + emb + proj
            + N_PATCHES * D + D + 2 * D + 2 * D_LOCAL
            + D_LOCAL * 256 + 256)


def _macs_bloco(d, t, mult=4):
    return t * (4 * d * d + 2 * mult * d * d) + 2 * t * t * d


def macs_forward(braco, ctx_bpe=38):
    """MACs forward aproximados por amostra (declarado, nao medido)."""
    if braco == "byte128":
        return CAMADAS_BYTE * _macs_bloco(D, CTX_BYTES) + CTX_BYTES * D * 256
    if braco == "bpe4096":
        return CAMADAS_BYTE * _macs_bloco(D, ctx_bpe) + ctx_bpe * D * 4096
    if braco in ("blt4", "blt4-sem-latente"):
        enc = L_ENC * N_PATCHES * _macs_bloco(D_LOCAL, PATCH)
        dec_camada = (_macs_bloco(D_LOCAL, CTX_BYTES)
                      + CTX_BYTES * D_LOCAL * D_LOCAL
                      + (N_PATCHES + 1) * D * D_LOCAL * 2
                      + 2 * CTX_BYTES * (N_PATCHES + 1) * D_LOCAL)
        return (L_BACKBONE * _macs_bloco(D, N_PATCHES) + enc
                + L_DEC * dec_camada + CTX_BYTES * D_LOCAL * 256)
    raise ValueError(braco)


def loss_por_byte(soma_ce_nats, bytes_alvo):
    assert bytes_alvo > 0
    return soma_ce_nats / bytes_alvo


def tempo_ate_alvo(curva, alvo=ALVO_NATS_BYTE):
    """Interpolacao linear na curva (passo, tempo_s, loss_byte).

    None se censurado (nunca atinge o alvo em 600 passos).
    """
    anterior = None
    for ponto in curva:
        if ponto["loss_byte_val"] <= alvo:
            if anterior is None:
                return ponto["tempo_s"]
            l0, l1 = anterior["loss_byte_val"], ponto["loss_byte_val"]
            t0, t1 = anterior["tempo_s"], ponto["tempo_s"]
            if l0 == l1:
                return t1
            return t0 + (t1 - t0) * (l0 - alvo) / (l0 - l1)
        anterior = ponto
    return None


# ---------------------------------------------------------------- gates
def _t_quantil_95(gl):
    tabela = {7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796,
              15: 1.753, 20: 1.725, 23: 1.714, 30: 1.697}
    if gl in tabela:
        return tabela[gl]
    return 1.645 if gl > 30 else tabela[min(tabela, key=lambda k: abs(k - gl))]


def ic_unilateral95(valores):
    n = len(valores)
    media = sum(valores) / n
    if n < 2:
        return media, None, None, None
    sd = math.sqrt(sum((x - media) ** 2 for x in valores) / (n - 1))
    margem = _t_quantil_95(n - 1) * sd / math.sqrt(n)
    return media, media - margem, media + margem, sd


def _geo(valores):
    return math.exp(sum(math.log(v) for v in valores) / len(valores)) \
        if valores else None


def gate_blt(d_vs_byte, razoes_tempo_alvo, d_vs_bpe=None,
             razoes_tempo_vs_bpe=None):
    """d = loss/byte blt4 - controlo (negativo melhor).

    Avanca por qualidade (sup95 < -0,005 e tempo-alvo <= 0,90x byte)
    OU por eficiencia (d medio <= +0,010 e tempo-alvo <= 0,75x byte).
    Dominado pelo BPE (pior loss que BPE > 0,010 sem ser mais rapido
    ate ao alvo) nao avanca: fica inconclusivo com flag.
    """
    media, inf, sup, sd = ic_unilateral95(d_vs_byte)
    geo = _geo(razoes_tempo_alvo)
    qualidade = sup is not None and sup < -0.005 and geo is not None and geo <= 0.90
    eficiencia = media <= 0.010 and geo is not None and geo <= 0.75
    dominado_bpe = False
    if d_vs_bpe is not None and razoes_tempo_vs_bpe:
        dominado_bpe = (sum(d_vs_bpe) / len(d_vs_bpe) > 0.010
                        and _geo(razoes_tempo_vs_bpe) >= 1.0)
    if (qualidade or eficiencia) and not dominado_bpe:
        veredito = "avanca"
    elif (inf is not None and inf > 0.020) or \
            (media > 0.010 and (geo is None or geo > 0.90)):
        veredito = "rejeita"
    else:
        veredito = "inconclusivo"
    return {"d_medio_vs_byte": media, "inf95": inf, "sup95": sup, "sd": sd,
            "razao_tempo_alvo_geo_vs_byte": geo,
            "via_qualidade": qualidade, "via_eficiencia": eficiencia,
            "dominado_por_bpe": dominado_bpe, "veredito": veredito}


# ---------------------------------------------------------------- modelo
def construir_blt(usar_latente=True):
    """BLT-lite em torch (import tardio: testes correm sem torch)."""
    import torch
    import torch.nn as nn
    import exp0003 as base

    class BlocoLocal(nn.Module):
        def __init__(self, d, cabecas, cross_dim=None):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.atn = nn.MultiheadAttention(d, cabecas, batch_first=True)
            self.cross = None
            if cross_dim:
                self.ln2 = nn.LayerNorm(d)
                self.cross = nn.MultiheadAttention(
                    d, cabecas, kdim=cross_dim, vdim=cross_dim,
                    batch_first=True)
            self.ln3 = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                     nn.Linear(4 * d, d))

        def forward(self, x, mascara, kv=None, mascara_cross=None):
            h = self.ln1(x)
            x = x + self.atn(h, h, h, attn_mask=mascara,
                             need_weights=False)[0]
            if self.cross is not None:
                h = self.ln2(x)
                x = x + self.cross(h, kv, kv, attn_mask=mascara_cross,
                                   need_weights=False)[0]
            return x + self.mlp(self.ln3(x))

    class BLTLite(nn.Module):
        def __init__(self):
            super().__init__()
            self.usar_latente = usar_latente
            self.emb_enc = nn.Embedding(256, D_LOCAL)
            self.pos_enc = nn.Embedding(PATCH, D_LOCAL)
            self.enc = nn.ModuleList(
                BlocoLocal(D_LOCAL, 4) for _ in range(L_ENC))
            self.proj = nn.Linear(D_LOCAL, D)
            self.pos_bb = nn.Embedding(N_PATCHES, D)
            self.backbone = nn.ModuleList(
                base.Bloco(D, 6) for _ in range(L_BACKBONE))
            self.ln_f = nn.LayerNorm(D)
            self.nulo = nn.Parameter(torch.zeros(1, 1, D))
            nn.init.normal_(self.nulo, std=0.02)
            self.emb_dec = nn.Embedding(256, D_LOCAL)
            self.pos_dec = nn.Embedding(PATCH, D_LOCAL)
            self.dec = nn.ModuleList(
                BlocoLocal(D_LOCAL, 4, cross_dim=D) for _ in range(L_DEC))
            self.ln_dec = nn.LayerNorm(D_LOCAL)
            self.saida = nn.Linear(D_LOCAL, 256)
            self.apply(self._iniciar)
            # mascaras fixas (float, -inf = proibido)
            m_enc = torch.triu(torch.full((PATCH, PATCH), float("-inf")), 1)
            m_bb = torch.triu(
                torch.full((N_PATCHES, N_PATCHES), float("-inf")), 1)
            m_dec = torch.full((CTX_BYTES, CTX_BYTES), float("-inf"))
            for t in range(CTX_BYTES):
                for s in range(CTX_BYTES):
                    if mesmo_patch(t, s):
                        m_dec[t, s] = 0.0
            m_cross = torch.full((CTX_BYTES, N_PATCHES + 1), float("-inf"))
            m_cross[:, 0] = 0.0  # token nulo sempre visivel
            if usar_latente:
                for t in range(CTX_BYTES):
                    for p in patches_visiveis(t):
                        m_cross[t, p + 1] = 0.0
            self.register_buffer("m_enc", m_enc)
            self.register_buffer("m_bb", m_bb)
            self.register_buffer("m_dec", m_dec)
            self.register_buffer("m_cross", m_cross)

        @staticmethod
        def _iniciar(m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

        def forward(self, x):
            # x: [B,128] bytes de entrada; saida [B,128,256] preve byte+1
            B = x.size(0)
            patches = x.view(B * N_PATCHES, PATCH)
            h = self.emb_enc(patches) + self.pos_enc(
                torch.arange(PATCH, device=x.device))
            for bloco in self.enc:
                h = bloco(h, self.m_enc)
            repr_patch = h[:, -1].view(B, N_PATCHES, D_LOCAL)
            lat = self.proj(repr_patch) + self.pos_bb(
                torch.arange(N_PATCHES, device=x.device))
            for bloco in self.backbone:
                lat = bloco(lat, self.m_bb)
            lat = self.ln_f(lat)
            kv = torch.cat([self.nulo.expand(B, 1, D), lat], dim=1)
            pos_patch = torch.arange(CTX_BYTES, device=x.device) % PATCH
            dec = self.emb_dec(x) + self.pos_dec(pos_patch)
            for bloco in self.dec:
                dec = bloco(dec, self.m_dec, kv=kv,
                            mascara_cross=self.m_cross)
            return self.saida(self.ln_dec(dec))

    return BLTLite()


def validar_params_blt(modelo=None):
    """Assert cedo da contagem BLT contra o modelo construido.

    Chamado no arranque de main() (preflight incluido), antes de
    carregar corpus/manifesto e de treinar qualquer braco: uma
    divergencia formula/modelo falha em segundos, nao depois de
    ~1h de byte/bpe. A construcao extra nao perturba as seeds:
    specs, init emparelhada e cada braco re-semeiam explicitamente.
    """
    if modelo is None:
        modelo = construir_blt(usar_latente=True)
    n_params = sum(p.numel() for p in modelo.parameters())
    assert n_params == params_blt4(), (n_params, params_blt4())
    return n_params


# ---------------------------------------------------------------- treino
def _preflight():
    """Treina merges BPE4096 so no treino (via lab/bpe.py) e sela hash."""
    import bpe as bpe_mod
    import exp0003 as base
    treino, _, corpus, _ = base.carregar_corpus()
    dados_treino = bytes(treino.tolist())
    merges = bpe_mod.treinar_merges(dados_treino, 4096)
    cod = bpe_mod.Codificador(merges, 4096)
    tok = cod.codificar(dados_treino)
    bpt = len(dados_treino) / len(tok)
    manifesto = {"merges": merges, "vocab": 4096,
                 "bytes_por_token_treino": bpt,
                 "ctx_iso_bytes": bpe_mod.ctx_iso_bytes(bpt),
                 "corpus_hash": corpus["hash_global"]}
    manifesto["hash"] = hashlib.sha256(
        json.dumps(manifesto, sort_keys=True).encode()).hexdigest()
    Path("blt-manifesto.json").write_text(json.dumps(manifesto))
    print(json.dumps({k: manifesto[k] for k in
                      ("bytes_por_token_treino", "ctx_iso_bytes", "hash")},
                     indent=2))


def _avaliar_bytes(modelo, modulos_val):
    """Loss/byte: janelas 129 bytes nao sobrepostas, 128 alvos/janela."""
    import torch
    import torch.nn.functional as F
    modelo.eval()
    soma, alvos = 0.0, 0
    with torch.no_grad():
        for m in sorted(modulos_val):
            dados = modulos_val[m]
            for ini in range(0, len(dados) - CTX_BYTES, CTX_BYTES):
                janela = dados[ini:ini + CTX_BYTES + 1]
                if len(janela) < CTX_BYTES + 1:
                    break
                logits = modelo(janela[:-1].unsqueeze(0)).view(-1, 256)
                soma += F.cross_entropy(logits, janela[1:],
                                        reduction="sum").item()
                alvos += CTX_BYTES
    modelo.train()
    return loss_por_byte(soma, alvos)


def _avaliar_bpe(modelo, toks_val, ctx, tam):
    import torch
    import torch.nn.functional as F
    modelo.eval()
    soma, bytes_alvo = 0.0, 0
    with torch.no_grad():
        for m in sorted(toks_val):
            dados = toks_val[m]
            for ini in range(0, len(dados) - ctx - 1, ctx):
                x = torch.tensor([dados[ini:ini + ctx]])
                y = dados[ini + 1:ini + ctx + 1]
                soma += F.cross_entropy(modelo(x).view(-1, 4096),
                                        torch.tensor(y),
                                        reduction="sum").item()
                bytes_alvo += sum(tam[t] for t in y)
    modelo.train()
    return loss_por_byte(soma, bytes_alvo)


def main():
    import torch
    import torch.nn.functional as F
    import bpe as bpe_mod
    import exp0003 as base

    validar_params_blt()  # assert cedo: antes de corpus e de treino
    if "--preflight" in os.sys.argv:
        _preflight(); return
    torch.set_num_threads(2)
    seed = int(os.environ.get("SEED", "1400"))
    assert seed in SEEDS
    manifesto = json.loads(Path("blt-manifesto.json").read_text())
    merges = [tuple(p) for p in manifesto["merges"]]
    ctx_bpe = manifesto["ctx_iso_bytes"]
    _, _, corpus, modulos = base.carregar_corpus()
    assert corpus["hash_global"] == manifesto["corpus_hash"]

    nomes = sorted(modulos["treino"])
    pesos = torch.tensor([len(modulos["treino"][m]) ** ALFA for m in nomes],
                         dtype=torch.double)
    probs = pesos / pesos.sum()

    # janelas partilhadas: (modulo, offset) por passo/batch, mesma seed
    ger_specs = torch.Generator().manual_seed(seed + 100000)
    specs = []
    for _ in range(PASSOS):
        esc = torch.multinomial(probs, BATCH, replacement=True,
                                generator=ger_specs)
        linha = []
        for i in esc.tolist():
            dados = modulos["treino"][nomes[i]]
            off = int(torch.randint(len(dados) - CTX_BYTES - 1, (1,),
                                    generator=ger_specs))
            linha.append((nomes[i], off))
        specs.append(linha)

    cod = bpe_mod.Codificador(merges, 4096)
    tam = bpe_mod.tamanhos_tokens(merges, 4096)
    toks = {c: {m: cod.codificar(bytes(t.tolist()))
                for m, t in d.items() if len(t) > 200}
            for c, d in modulos.items()}

    # init emparelhada do corpo byte (backbone BLT copia blocos 0..10)
    torch.manual_seed(seed)
    m0 = base.Transformer(D, CAMADAS_BYTE, 6, CTX_BYTES, vocab=256)
    estado0 = {k: v.clone() for k, v in m0.state_dict().items()}
    del m0

    resultados = []
    rot = seed % len(BRACOS)
    for braco in BRACOS[rot:] + BRACOS[:rot]:
        torch.manual_seed(seed + 555)
        if braco == "byte128":
            modelo = base.Transformer(D, CAMADAS_BYTE, 6, CTX_BYTES, vocab=256)
            with torch.no_grad():
                for k, v in modelo.state_dict().items():
                    v.copy_(estado0[k])
        elif braco == "bpe4096":
            modelo = base.Transformer(D, CAMADAS_BYTE, 6, ctx_bpe, vocab=4096)
            with torch.no_grad():
                for k, v in modelo.state_dict().items():
                    if k in estado0 and v.shape == estado0[k].shape:
                        v.copy_(estado0[k])
                g = torch.Generator().manual_seed(seed + 777)
                modelo.emb.weight.normal_(0, 0.02, generator=g)
                modelo.emb.weight[:256].copy_(estado0["emb.weight"])
        else:
            modelo = construir_blt(usar_latente=(braco == "blt4"))
            with torch.no_grad():
                for i in range(L_BACKBONE):
                    modelo.backbone[i].load_state_dict(
                        {k.split(".", 2)[2]: v for k, v in estado0.items()
                         if k.startswith(f"blocos.{i}.")})
                modelo.ln_f.load_state_dict(
                    {k.split(".", 1)[1]: v for k, v in estado0.items()
                     if k.startswith("ln_f.")})
                modelo.pos_bb.weight.copy_(estado0["pos.weight"][:N_PATCHES])
        params = list(modelo.parameters())
        n_params = sum(p.numel() for p in params)
        if braco.startswith("blt4"):
            validar_params_blt(modelo)  # cinto: ja validado no arranque
        opt = torch.optim.AdamW(
            [{"params": [p for p in params if p.dim() >= 2],
              "weight_decay": 0.1},
             {"params": [p for p in params if p.dim() < 2],
              "weight_decay": 0.0}],
            lr=LR, betas=(0.9, 0.95))
        curva, t0 = [], time.perf_counter()
        for passo in range(1, PASSOS + 1):
            xs, ys = [], []
            for nome_mod, off in specs[passo - 1]:
                if braco == "bpe4096":
                    dados_tok = toks["treino"][nome_mod]
                    n_bytes = len(modulos["treino"][nome_mod])
                    j = min(int(off * len(dados_tok) / n_bytes),
                            len(dados_tok) - ctx_bpe - 2)
                    xs.append(dados_tok[j:j + ctx_bpe])
                    ys.append(dados_tok[j + 1:j + ctx_bpe + 1])
                else:
                    janela = modulos["treino"][nome_mod][
                        off:off + CTX_BYTES + 1]
                    xs.append(janela[:-1]); ys.append(janela[1:])
            x = torch.stack(xs) if braco != "bpe4096" else torch.tensor(xs)
            y = torch.stack(ys) if braco != "bpe4096" else torch.tensor(ys)
            vocab = 4096 if braco == "bpe4096" else 256
            loss = F.cross_entropy(modelo(x).view(-1, vocab), y.view(-1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            if passo % 100 == 0:
                lb = (_avaliar_bpe(modelo, toks["validacao"], ctx_bpe, tam)
                      if braco == "bpe4096"
                      else _avaliar_bytes(modelo, modulos["validacao"]))
                curva.append({"passo": passo,
                              "tempo_s": round(time.perf_counter() - t0, 2),
                              "loss_byte_val": round(lb, 5)})
        dt = time.perf_counter() - t0
        r = {"condicao": braco, "seed": seed, "params": n_params,
             "posicoes_backbone": (CTX_BYTES if braco == "byte128"
                                   else ctx_bpe if braco == "bpe4096"
                                   else N_PATCHES),
             "macs_forward_aprox": macs_forward(braco, ctx_bpe),
             "loss_byte_final": curva[-1]["loss_byte_val"],
             "tempo_s": round(dt, 2),
             "tempo_ate_alvo_s": tempo_ate_alvo(curva),
             "curva": curva}
        resultados.append(r)
        print(f"COND {braco} seed={seed} loss_byte={r['loss_byte_final']} "
              f"tempo={r['tempo_s']} alvo={r['tempo_ate_alvo_s']}",
              flush=True)
    Path("blt.json").write_text(json.dumps(
        {"experimento": "BLT-LITE-PATCH4", "seed": seed,
         "manifesto_hash": manifesto["hash"], "ctx_bpe": ctx_bpe,
         "resultados": resultados}, indent=2))


if __name__ == "__main__":
    main()
