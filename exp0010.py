"""EXP-0010 piloto tecnico Muon vs AdamW (nao cientifico)."""
import argparse,copy,json,math,time
from pathlib import Path
import torch
import torch.nn.functional as F
import exp0003 as base
PARAMS=21_441_792
def lote(modulos,batch,ctx,ger):
    nomes=sorted(modulos); p=torch.tensor([len(modulos[m])**0.1 for m in nomes],dtype=torch.double); p=p/p.sum()
    esc=torch.multinomial(p,batch,replacement=True,generator=ger); xs=[];ys=[]
    for i in esc.tolist():
        d=modulos[nomes[i]]; j=int(torch.randint(len(d)-ctx-1,(1,),generator=ger)); xs.append(d[j:j+ctx]); ys.append(d[j+1:j+ctx+1])
    return torch.stack(xs),torch.stack(ys)
def treinar(metodo,seed,cfg,val,modulos,estado):
    modelo=base.Transformer(cfg["d"],cfg["camadas"],cfg["cabecas"],cfg["ctx"]); modelo.load_state_dict(copy.deepcopy(estado))
    params=list(modelo.parameters()); m=[torch.zeros_like(p) for p in params]; h=[torch.ones_like(p)*1e-4 for p in params]
    com=[q for q in params if q.dim()>=2]; sem=[q for q in params if q.dim()<2]; opt=torch.optim.AdamW([{"params":com,"weight_decay":0.1},{"params":sem,"weight_decay":0.0}],lr=cfg.get("lr_adamw",3e-3),betas=(0.9,0.95)) if metodo=="adamw" else None
    ger=torch.Generator().manual_seed(seed+100000); ger_h=torch.Generator().manual_seed(seed+200000); t0=time.time(); t_hess=0.0
    for passo in range(1,cfg["passos"]+1):
        x,y=lote(modulos["treino"],cfg["batch"],cfg["ctx"],ger)
        loss=F.cross_entropy(modelo(x).view(-1,256),y.view(-1)); assert math.isfinite(loss.item())
        if metodo=="adamw":
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
        else:
            grads=torch.autograd.grad(loss,params)
            with torch.no_grad():
                for i,p in enumerate(params):
                    g=grads[i].detach(); m[i]=0.95*m[i]+g
                    if p.dim()==2:
                        u=m[i].clone(); u=u/(u.norm()+1e-12)
                        for _ in range(5): u=1.5*u-0.5*u@(u.T@u)
                        p-=0.02*u+0.02*0.1*p
                    else:
                        h[i]=0.999*h[i]+0.001*g*g; p-=cfg["lr_adamw"]* (0.9*m[i] if False else g)/(h[i].sqrt()+1e-8)
    dt=time.time()-t0; v=base.avaliar(modelo,val,cfg["batch"],cfg["ctx"])
    return {"metodo":metodo,"loss_validacao_final":round(v,4),"tempo_s":round(dt,2),"tempo_hessiana_s":round(t_hess,2),"tokens_por_segundo":round(cfg["passos"]*cfg["batch"]*cfg["ctx"]/dt,1)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--piloto",action="store_true"); ap.add_argument("--afinacao",action="store_true"); ap.add_argument("--seed",type=int,default=68); ap.add_argument("--grade-adamw",action="store_true"); a=ap.parse_args()
    cfg=dict(d=384,camadas=12,cabecas=6,ctx=128,batch=8,passos=100 if (a.piloto or a.afinacao or a.grade_adamw) else 600,lr=3e-4,gamma=0.05,lr_adamw=1e-3)
    _,val,corpus,modulos=base.carregar_corpus(); seed=a.seed; torch.manual_seed(seed)
    m0=base.Transformer(cfg["d"],cfg["camadas"],cfg["cabecas"],cfg["ctx"]); assert sum(p.numel() for p in m0.parameters())==PARAMS
    estado=copy.deepcopy(m0.state_dict())
    if a.grade_adamw:
        res=[]
        for lr in [1e-3,2e-3,3e-3,5e-3]:
            cfg["lr_adamw"]=lr; r=treinar("adamw",seed,cfg,val,modulos,estado); r["lr_adamw"]=lr; res.append(r); print(r,flush=True)
    elif a.afinacao:
        res=[]
        for gamma in [0.01,0.03,0.05,0.10]:
            cfg["gamma"]=gamma; cfg["lr"]=6e-4; r=treinar("muon",seed,cfg,val,modulos,estado); r["gamma"]=gamma; r["lr"]=6e-4; res.append(r); print(r,flush=True)
        for lr in [3e-4,4.8e-4,7.5e-4]:
            cfg["gamma"]=0.05; cfg["lr"]=lr; r=treinar("muon",seed,cfg,val,modulos,estado); r["gamma"]=0.05; r["lr"]=lr; res.append(r); print(r,flush=True)
    else:
        res=[treinar(x,seed,cfg,val,modulos,estado) for x in ["adamw","muon"]]
    Path("exp0010-grade-adamw.json" if a.grade_adamw else "exp0010-afinacao.json" if a.afinacao else "exp0010-piloto.json" if a.piloto else f"exp0010-seed{seed}.json").write_text(json.dumps({"experimento":"EXP-0010-SOPHIA-PILOTO","cientifico":False,"config":cfg,"resultados":res},indent=2))
    for r in res: print(f"EXP-0010 {r['metodo']} loss={r['loss_validacao_final']} tempo={r['tempo_s']} hess={r['tempo_hessiana_s']}")
if __name__=="__main__": main()
