"""Gates pilha-v4 vocab: adicoes contra anterior + final/ISO32768.

avanca exige 12/12, sonda12/12, diff<=-0,005, alvo>=10/12,
tempo<=0,90, tokens<=0,90, bytes<=0,92, >=9/12 tempo,
sup95(log)<0. MoE: cobertura>=0,90, experts/token[1,8;2,2],
mortos0; overflow EC=0, AUXFREE<=0,05. Final/ISO32768 forte:
tempo<=0,65, bytes<=0,68, diff<=-0,05. Censura nao promove.
"""
import glob, json, math, statistics
SEEDS=list(range(7100,7112)); ALVO=1.70
BRACOS=["ISO_32768","ISO_32768_RELU2","LARGO_24576",
        "LARGO_24576_RELU2","LARGO_24576_RELU2_AUXFREE",
        "LARGO_24576_RELU2_EC"]
PARES=[("iso_relu2","ISO_32768","ISO_32768_RELU2"),
       ("largo_vs_iso","ISO_32768","LARGO_24576"),
       ("largo_relu2","LARGO_24576","LARGO_24576_RELU2"),
       ("auxfree","LARGO_24576_RELU2","LARGO_24576_RELU2_AUXFREE"),
       ("ec","LARGO_24576_RELU2","LARGO_24576_RELU2_EC"),
       ("ec_vs_auxfree","LARGO_24576_RELU2_AUXFREE",
        "LARGO_24576_RELU2_EC"),
       ("final_auxfree","ISO_32768","LARGO_24576_RELU2_AUXFREE"),
       ("final_ec","ISO_32768","LARGO_24576_RELU2_EC")]

def _sup95_log(rs):
    if len(rs)<2: return None
    logs=[math.log(r) for r in rs]; n=len(logs)
    m=sum(logs)/n
    sd=math.sqrt(sum((x-m)**2 for x in logs)/(n-1))
    t={9:1.833,10:1.812,11:1.796}.get(n-1,1.645)
    return m+t*sd/math.sqrt(n)

def _alvo(r):
    return r.get("alvos",{}).get(str(ALVO)) or {
      "alcancou":r.get("alcancou",False),
      "tempo_ate_alvo_s":r.get("tempo_ate_alvo_s"),
      "tokens_ate_alvo":r.get("tokens_ate_alvo"),
      "bytes_ate_alvo":r.get("bytes_ate_alvo")}

def comparar(pares,base,cand):
    diffs=[];rt=[];rtok=[];rb=[];rtotal=[];limites=[]
    vloss=vtempo=alc_b=alc_c=erros=validos=sonda_ok=0
    cob=[];ept=[];mortos=[];overflow=[]
    for seed in SEEDS:
        r=pares.get(seed,{});b,c=r.get(base),r.get(cand)
        if not b or not c or "erro" in b or "erro" in c:
            erros+=1;continue
        validos+=1
        diffs.append(c["loss_byte_final"]-b["loss_byte_final"])
        vloss+=c["loss_byte_final"]<b["loss_byte_final"]
        rtotal.append(c["tempo_treino_s"]/b["tempo_treino_s"])
        sonda_ok+=bool(c.get("sonda_causal",{}).get("passa"))
        if c.get("moe"):
            cob.append(c["moe"]["cobertura_media"])
            ept.append(c["moe"]["experts_por_token"])
            mortos.append(c["moe"]["experts_mortos"])
            overflow.append(c["moe"]["overflow_medio"])
        ab,ac=_alvo(b),_alvo(c)
        alc_b+=bool(ab["alcancou"]);alc_c+=bool(ac["alcancou"])
        if ab["alcancou"] and ac["alcancou"]:
            rt.append(ac["tempo_ate_alvo_s"]/ab["tempo_ate_alvo_s"])
            rtok.append(ac["tokens_ate_alvo"]/ab["tokens_ate_alvo"])
            rb.append(ac["bytes_ate_alvo"]/ab["bytes_ate_alvo"])
            vtempo+=ac["tempo_ate_alvo_s"]<ab["tempo_ate_alvo_s"]
        elif ac["alcancou"]:
            vtempo+=1
            limites.append(ac["tempo_ate_alvo_s"]/b["tempo_treino_s"])
    med=lambda xs:statistics.median(xs) if xs else None
    return {"base":base,"candidato":cand,"validos":validos,
      "erros":erros,"sonda_ok":sonda_ok,
      "diff_loss_final_medio":sum(diffs)/len(diffs) if diffs else None,
      "diffs_loss":[round(d,4) for d in diffs],
      "vitorias_loss":vloss,"alcancou_base":alc_b,
      "alcancou_candidato":alc_c,"razao_tempo_mediana":med(rt),
      "razao_tokens_mediana":med(rtok),
      "razao_bytes_mediana":med(rb),
      "razao_tempo_total_mediana":med(rtotal),
      "limite_superior_censura":med(limites),
      "vitorias_tempo":vtempo,
      "sup95_log_tempo":_sup95_log(rt) if rt else None,
      "cobertura_mediana":med(cob),
      "experts_por_token_mediano":med(ept),
      "experts_mortos_mediano":med(mortos),
      "overflow_mediano":med(overflow)}

def veredito(c,moe=False,overflow_max=0.0):
    if c["validos"]!=12 or c["erros"]:return "incompleto"
    if c["sonda_ok"]!=12:return "invalido_causalidade"
    diff,med=c["diff_loss_final_medio"],c["razao_tempo_mediana"]
    forte=(diff is not None and diff<=-0.005
      and c["alcancou_base"]>=10 and c["alcancou_candidato"]>=10
      and med is not None and med<=0.90
      and c["razao_tokens_mediana"] is not None
      and c["razao_tokens_mediana"]<=0.90
      and c["razao_bytes_mediana"] is not None
      and c["razao_bytes_mediana"]<=0.92
      and c["vitorias_tempo"]>=9
      and c["sup95_log_tempo"] is not None
      and c["sup95_log_tempo"]<0)
    if moe:
        forte=forte and c["cobertura_mediana"] is not None \
          and c["cobertura_mediana"]>=0.90 \
          and c["experts_por_token_mediano"] is not None \
          and 1.8<=c["experts_por_token_mediano"]<=2.2 \
          and c["experts_mortos_mediano"]==0 \
          and c["overflow_mediano"] is not None \
          and c["overflow_mediano"]<=overflow_max
    if forte:return "avanca"
    tempo=med if med is not None else c["limite_superior_censura"]
    if diff is not None and diff<=-0.005 and tempo is not None and tempo<=0.97:
        return "sinal"
    if (diff is not None and diff>=0.005) or (med is not None and med>=1.05):
        return "rejeita"
    return "inconclusivo"

def final_forte(c):
    return (c["validos"]==12 and c["sonda_ok"]==12
      and c["diff_loss_final_medio"] is not None
      and c["diff_loss_final_medio"]<=-0.05
      and c["razao_tempo_mediana"] is not None
      and c["razao_tempo_mediana"]<=0.65
      and c["razao_bytes_mediana"] is not None
      and c["razao_bytes_mediana"]<=0.68
      and c["vitorias_tempo"]>=9
      and c["sup95_log_tempo"] is not None
      and c["sup95_log_tempo"]<0)

def veredito_geral(comp,verd):
    if "invalido_causalidade" in verd.values():
        return "invalido_causalidade"
    if "incompleto" in verd.values():return "incompleto"
    base_ok=verd["largo_relu2"]=="avanca"
    if base_ok and verd["ec"]=="avanca" and final_forte(comp["final_ec"]):
        return "promove_pilha_v4_ec"
    if base_ok and verd["auxfree"]=="avanca" and final_forte(comp["final_auxfree"]):
        return "promove_pilha_v4_auxfree"
    if base_ok and "avanca" in (verd["ec"],verd["auxfree"]):
        return "sinal_pilha_v4"
    if verd["iso_relu2"]=="avanca" and not base_ok:
        return "relu2_so_iso"
    if "sinal" in verd.values():return "sinal"
    if verd["largo_relu2"]=="rejeita":
        return "rejeita_pilha_v4"
    return "inconclusivo"

def main():
    pares={};determinismo_ok=True;div_max=0.0
    for path in glob.glob("resultados/**/*.json",recursive=True):
        try:d=json.loads(open(path).read())
        except Exception:continue
        if d.get("experimento")!="PILHA-V4-VOCAB":continue
        pares[d["seed"]]={r["condicao"]:r for r in d["resultados"]}
        for r in d["resultados"]:
            div=r.get("divergencia_reavaliacao")
            if div is not None:
                div_max=max(div_max,div)
                if div>1e-4:determinismo_ok=False
    comp={nome:comparar(pares,b,c) for nome,b,c in PARES}
    verd={"iso_relu2":veredito(comp["iso_relu2"]),
          "largo_vs_iso":veredito(comp["largo_vs_iso"]),
          "largo_relu2":veredito(comp["largo_relu2"]),
          "auxfree":veredito(comp["auxfree"],moe=True,overflow_max=0.05),
          "ec":veredito(comp["ec"],moe=True,overflow_max=0.0)}
    print(json.dumps({"experimento":"PILHA-V4-VOCAB","alvo":ALVO,
      "comparacoes":comp,"vereditos":verd,
      "final_forte":{"auxfree":final_forte(comp["final_auxfree"]),
                     "ec":final_forte(comp["final_ec"])},
      "veredito_geral":veredito_geral(comp,verd),
      "determinismo_ok":determinismo_ok,
      "divergencia_maxima":div_max},indent=1))

if __name__=="__main__":main()
