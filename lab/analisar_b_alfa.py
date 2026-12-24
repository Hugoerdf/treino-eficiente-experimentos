"""Gate confirmação B-alfa: diff pareado vs fixo -0.75, 12 seeds."""
import glob, json, math, statistics, sys
T95={11:1.7959}
def analisar(pares):
    d=[b-c for b,c in pares]; n=len(d); m=statistics.mean(d)
    sd=statistics.stdev(d) if n>1 else 0.0
    sup=m+T95.get(n-1,1.96)*sd/math.sqrt(n)
    vit=sum(x<0 for x in d)
    if n<12: v="inconclusivo_incompleto"
    elif m<=-0.010 and sup<0 and vit>=9: v="promove_b_alfa"
    elif m>=-0.005: v="nao_promove_manter_fixo"
    else: v="inconclusivo"
    return dict(n=n,diff_medio=round(m,6),sup95=round(sup,6),vitorias=vit,veredito=v,diffs=[round(x,6) for x in d])
if __name__=="__main__":
    pares=[]
    for f in sorted(glob.glob(sys.argv[1] if len(sys.argv)>1 else "**/b-alfa-confirm.json",recursive=True)):
        r={x["condicao"]:x["loss_validacao_final"] for x in json.load(open(f))["resultados"]}
        pares.append((r["B-alfa base=-0.75 k=4 upd=sequencia"],r["CONTROLO fixo -0.75"]))
    print(json.dumps(analisar(pares),indent=2))
