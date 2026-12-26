"""Gate screening cobertura de posicoes: BLOCO-RELOCADO vs IID
pareado por seed. Primario tokens/tempo-ate-qualidade (loss<=2,50),
guardas loss final + AUC. PASSO-64 so diagnostico."""
import glob, json, math, statistics

CONTROLO = "IID"
ELEGIVEIS = ["BLOCO-RELOCADO"]
DIAGNOSTICO = ["BLOCO-FIXO", "PASSO-64"]
GRUPO_POR_BRACO = {"BLOCO-RELOCADO": "primario",
                   "BLOCO-FIXO": "placebo",
                   "PASSO-64": "diagnostico"}


def _t95(gl):
    tabela = {7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796,
              15: 1.753, 20: 1.725, 23: 1.714, 30: 1.697}
    if gl in tabela:
        return tabela[gl]
    return 1.645 if gl > 30 else tabela[min(tabela, key=lambda k: abs(k - gl))]


def _ic95(valores):
    n = len(valores)
    media = statistics.mean(valores)
    if n < 2:
        return media, None, None
    sd = statistics.stdev(valores)
    margem = _t95(n - 1) * sd / math.sqrt(n)
    return media, media - margem, media + margem


def _geo(valores):
    return math.exp(statistics.mean(math.log(v) for v in valores))


def gate_braco(pares):
    """pares: lista de dicts por seed com d_loss, d_auc,
    razao_tokens/razao_tempo_alvo (None se censurado a direita num
    dos lados). Promove so com ganho de tokens provado E qualidade
    nao pior (meta: igual/melhor em menos tokens/tempo)."""
    n = len(pares)
    if n != 12:
        return {"n": n, "veredito": "incompleto"}
    d_loss = [p["d_loss"] for p in pares]
    d_auc = [p["d_auc"] for p in pares]
    validos = [p for p in pares if p["razao_tokens"] is not None]
    censurados = n - len(validos)
    m_loss, inf_loss, sup_loss = _ic95(d_loss)
    base = {"n": n, "censurados": censurados,
             "d_loss_medio": round(m_loss, 6),
             "d_loss_inf95": round(inf_loss, 6),
             "d_loss_sup95": round(sup_loss, 6),
             "d_auc_medio": round(statistics.mean(d_auc), 6),
             "vitorias_loss": sum(1 for d in d_loss if d < 0)}
    if censurados > 2:
        return {**base, "veredito": "inconclusivo_censura"}
    razoes_tok = [p["razao_tokens"] for p in validos]
    razoes_tempo = [p["razao_tempo_alvo"] for p in validos]
    geo_tok, geo_tempo = _geo(razoes_tok), _geo(razoes_tempo)
    _, _, sup_log = _ic95([math.log(r) for r in razoes_tok])
    vitorias_tok = sum(1 for r in razoes_tok if r < 1)
    base.update({"razao_tokens_geo": round(geo_tok, 4),
                 "razao_tempo_alvo_geo": round(geo_tempo, 4),
                 "razao_tokens_sup95": round(math.exp(sup_log), 4),
                 "vitorias_tokens": vitorias_tok})
    promove = (geo_tok <= 0.90 and sup_log < 0 and geo_tempo <= 0.92
               and vitorias_tok >= 8
               and m_loss <= 0.005 and sup_loss <= 0.010
               and statistics.mean(d_auc) <= 0.005)
    base["veredito"] = "promove" if promove else "nao_promove"
    return base


def gate(por_braco):
    """por_braco: {braco: pares}. Veredito de familia com trava de
    artefacto de grelha (so BLOCO-FIXO ganha = alinhamento com a
    grelha de avaliacao/repeticao exata, nao mecanismo)."""
    res = {b: gate_braco(p) for b, p in por_braco.items()}
    if any(res[b]["veredito"] == "incompleto" for b in ELEGIVEIS):
        return {"veredito": "incompleto", "bracos": res}
    promovem = [b for b in ELEGIVEIS if res[b]["veredito"] == "promove"]
    if not promovem and res.get("BLOCO-FIXO", {}).get(
            "veredito") == "promove":
        # so a grelha fixa alinhada a avaliacao ganha: artefacto,
        # nao mecanismo de cobertura
        return {"veredito": "artefacto_grelha_nao_promove",
                "bracos": res}
    if promovem:
        escolhido = min(promovem,
                        key=lambda b: res[b]["razao_tokens_geo"])
        return {"veredito": "promove_familia", "escolhido": escolhido,
                "bracos": res}
    if any(res[b]["veredito"] == "inconclusivo_censura"
           for b in ELEGIVEIS):
        return {"veredito": "inconclusivo_censura", "bracos": res}
    melhor_geo = min(res[b]["razao_tokens_geo"] for b in ELEGIVEIS)
    melhor_loss = min(res[b]["d_loss_medio"] for b in ELEGIVEIS)
    if melhor_geo >= 0.98 and melhor_loss > -0.005:
        return {"veredito": "rejeita_familia", "bracos": res}
    return {"veredito": "sem_promocao", "bracos": res}


def _pares(por_seed_grupo, braco):
    """Pareia com o IID do MESMO job/grupo: tempo entre runners
    diferentes nao e comparavel."""
    grupo = GRUPO_POR_BRACO[braco]
    pares = []
    for seed in sorted(s for s, g in por_seed_grupo if g == grupo):
        r = por_seed_grupo[(seed, grupo)]
        if "erro" in r.get(braco, {}) or "erro" in r.get(CONTROLO, {}):
            continue
        c, x = r[CONTROLO], r[braco]
        censurado = (c["tokens_ate_alvo"] is None
                     or x["tokens_ate_alvo"] is None)
        pares.append({
            "d_loss": x["loss_validacao_final"]
                      - c["loss_validacao_final"],
            "d_auc": x["auc_loss"] - c["auc_loss"],
            "razao_tokens": None if censurado else
                x["tokens_ate_alvo"] / c["tokens_ate_alvo"],
            "razao_tempo_alvo": None if censurado else
                x["tempo_ate_alvo_s"] / c["tempo_ate_alvo_s"]})
    return pares


def _diagnostico_erros(por_seed_grupo):
    """Erros por braco/seed: um n=0 nunca deve ficar sem causa."""
    erros = {b: [] for b in ELEGIVEIS + DIAGNOSTICO}
    for braco, grupo in GRUPO_POR_BRACO.items():
        for (seed, g), r in sorted(por_seed_grupo.items()):
            if g != grupo:
                continue
            for nome in (CONTROLO, braco):
                if "erro" in r.get(nome, {}):
                    erros[braco].append(
                        {"seed": seed, "grupo": grupo, "braco": nome,
                         "erro": r[nome]["erro"]})
                elif nome not in r:
                    erros[braco].append(
                        {"seed": seed, "grupo": grupo, "braco": nome,
                         "erro": "braco_ausente_no_artefacto"})
    return erros


def main():
    por_seed_grupo = {}
    for f in sorted(glob.glob("**/cobertura_posicoes.json",
                              recursive=True)):
        d = json.loads(open(f).read())
        chave = (d["seed"], d["grupo"])
        assert chave not in por_seed_grupo, f"duplicado {chave}"
        por_seed_grupo[chave] = {x["condicao"]: x
                                 for x in d["resultados"]}
    por_braco = {b: _pares(por_seed_grupo, b)
                 for b in ELEGIVEIS + DIAGNOSTICO}
    out = gate(por_braco)
    out["diagnosticos"] = {b: out["bracos"].pop(b, None)
                           for b in DIAGNOSTICO}
    out["artefactos_por_grupo"] = {
        g: sum(1 for _, gg in por_seed_grupo if gg == g)
        for g in sorted(set(GRUPO_POR_BRACO.values()))}
    out["erros"] = _diagnostico_erros(por_seed_grupo)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
