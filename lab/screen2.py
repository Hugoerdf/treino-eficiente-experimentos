"""BATCH-0001 screening T2-T5 vs AdamW controle, 100 passos."""
import argparse,copy,json,math,time
from pathlib import Path
import torch
import torch.nn.functional as F
import exp0003 as base
PARAMS=21_441_792
def lote(modulos,batch,ctx,ger,alfa=0.1):
    nomes=sorted(modulos); p=torch.tensor([len(modulos[m])**alfa for m in nomes],dtype=torch.double); p=p/p.sum()
    esc=torch.multinomial(p,batch,replacement=True,generator=ger); xs=[];ys=[]
    for i in esc.tolist():
        d=modulos[nomes[i]]; j=int(torch.randint(len(d)-ctx-1,(1,),generator=ger)); xs.append(d[j:j+ctx]); ys.append(d[j+1:j+ctx+1])
    return torch.stack(xs),torch.stack(ys)
def treinar(teoria,seed,cfg,val,modulos,estado):
    modelo=base.Transformer(cfg["d"],cfg["camadas"],cfg["cabecas"],cfg["ctx"]); modelo.load_state_dict(copy.deepcopy(estado))
    params=list(modelo.parameters()); com=[p for p in params if p.dim()>=2]; sem=[p for p in params if p.dim()<2]
    opt=torch.optim.AdamW([{"params":com,"weight_decay":0.0 if teoria=="wd0" else 0.1},{"params":sem,"weight_decay":0.0}],lr={"controle":1e-3,"lr2":2e-3,"wd0":1e-3,"T2":1e-3,"T5":1e-3}[teoria],betas=(0.9,0.95))
    ger=torch.Generator().manual_seed(seed+100000); ema_grad=[torch.zeros_like(p) for p in params]; t0=time.time()
    for passo in range(1,cfg["passos"]+1):
        alfa=0.05 if teoria=="T3" else 0.1
        x,y=lote(modulos["treino"],cfg["batch"],cfg["ctx"],ger,alfa)
        loss=F.cross_entropy(modelo(x).view(-1,256),y.view(-1)); assert math.isfinite(loss.item())
        opt.zero_grad(set_to_none=True); loss.backward()
        with torch.no_grad():
            for i,p in enumerate(params):
                if p.grad is None: continue
                if teoria=="T2":
                    ema_grad[i]=0.9*ema_grad[i]+0.1*p.grad.abs(); p.grad*=torch.clamp(1.0/(1.0+ema_grad[i]*10),0.8,1.2)
                elif teoria=="T4":
                    ema_grad[i]=0.9*ema_grad[i]+0.1*p.grad; conflito=(p.grad*ema_grad[i]<0); p.grad=torch.where(conflito,p.grad*0.5,p.grad)
                elif teoria=="T5" and passo%2==0:
                    p.grad*=1.1
        torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
    dt=time.time()-t0; v=base.avaliar(modelo,val,cfg["batch"],cfg["ctx"])
    return {"teoria":teoria,"loss_validacao_final":round(v,4),"tempo_s":round(dt,2)}
def main():
    cfg=dict(d=384,camadas=12,cabecas=6,ctx=128,batch=8,passos=100)
    _,val,corpus,modulos=base.carregar_corpus(); seed=69; torch.manual_seed(seed)
    m0=base.Transformer(cfg["d"],cfg["camadas"],cfg["cabecas"],cfg["ctx"]); assert sum(p.numel() for p in m0.parameters())==PARAMS
    estado=copy.deepcopy(m0.state_dict()); res=[treinar(t,seed,cfg,val,modulos,estado) for t in ["controle","lr2","wd0","T2","T5"]]
    Path("screen2.json").write_text(json.dumps({"experimento":"BATCH-0001-SCREENING","cientifico":False,"resultados":res},indent=2))
    for r in res: print(f"BATCH {r['teoria']} loss={r['loss_validacao_final']} tempo={r['tempo_s']}",flush=True)
if __name__=="__main__": main()
