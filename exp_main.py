import numpy as np, torch, torch.nn as nn, json, math, pickle, common as c
import exp_modal_lib as ML
clf=pickle.load(open('modal_clf.pkl','rb'))
from sklearn.metrics import roc_auc_score
from scipy.stats import norm
torch.manual_seed(0); torch.set_num_threads(2); rng=np.random.default_rng(1)
NOBJ=70; NTR=55
objs={m:[c.make_object(rng,m) for _ in range(NOBJ)] for m in c.MATS}
def taps(o,k): return [c.synth(rng,o) for _ in range(k)]
Xtr,ytr,mtr=[],[],[]; test=[]
for mi,m in enumerate(c.MATS):
    for i,o in enumerate(objs[m]):
        if i<NTR:
            for x in taps(o,6): Xtr.append(c.logmel(x)); ytr.append(o["mu"]); mtr.append(mi)
        else:
                xs=taps(o,3); test.append((mi,o,[c.logmel(x) for x in xs],xs))
Xtr=torch.stack(Xtr)[:,None]; ytr=torch.tensor(ytr); mtr=torch.tensor(mtr)
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        s.emb=nn.Linear(64,32); s.cls=nn.Linear(32,7); s.mu=nn.Linear(32,2)
    def forward(s,x):
        e=torch.relu(s.emb(s.f(x))); o=s.mu(e); return s.cls(e),o[:,0],torch.nn.functional.softplus(o[:,1])+0.04,e
net=Net(); opt=torch.optim.Adam(net.parameters(),2e-3)
for ep in range(35):
    perm=torch.randperm(len(Xtr)); net.train(); tot=0
    for b in range(0,len(perm),64):
        idx=perm[b:b+64]; lo,m,s,_=net(Xtr[idx])
        nll=(torch.log(s)+0.5*((ytr[idx]-m)/s)**2).mean()
        loss=nn.functional.cross_entropy(lo,mtr[idx])+0.3*nll
        opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()
    if ep%5==4: print("ep",ep,round(tot,2),flush=True)
torch.save(net.state_dict(),"net.pt")
net.eval()
# per-object predictions
rows=[]
with torch.no_grad():
    for mi,o,T,xs in test:
        lo,m,s,e=net(torch.stack(T)[:,None])
        pm=torch.softmax(lo,1).mean(0).numpy()
        mm=m.mean().item(); ss=math.sqrt((s**2).mean().item()+m.var(unbiased=False).item())
        fv=[]
        for x in xs[:2]:
            with torch.enable_grad(): r=ML.fit(x)
            fv.append([math.log(r['eta']),math.log(r['tau']),math.log(r['f1'])])
        pmod=clf.predict_proba(np.array(fv)).mean(0)
        pf=pm*pmod; pf=pf/pf.sum()
        rows.append(dict(mat=c.MATS[mi],mi=mi,mu=o["mu"],pm=pm,pmod=pmod,pf=pf,m=mm,s=ss,obj=o))
acc_mat=np.mean([r["pm"].argmax()==r["mi"] for r in rows])
mae=np.mean([abs(r["m"]-r["mu"]) for r in rows])
mat_mean=np.array([c.PROPS[m]["mu"][0] for m in c.MATS]); mat_sd=np.array([c.PROPS[m]["mu"][1] for m in c.MATS])
mae_oracle=np.mean([abs(mat_mean[r["mi"]]-r["mu"]) for r in rows]); mae_fixed=np.mean([abs(0.5-r["mu"]) for r in rows])
groups={}
for m in c.MATS: groups.setdefault(c.LOOK[m],[]).append(c.MATS.index(m))
def look_post(mi):
    g=groups[c.LOOK[c.MATS[mi]]]; p=np.zeros(7); p[g]=1/len(g); return p
mae_look=np.mean([abs((look_post(r["mi"])*mat_mean).sum()-r["mu"]) for r in rows])
# confusion
conf=np.zeros((7,7))
for r in rows: conf[r["mi"],r["pm"].argmax()]+=1
# grasps
def P_mix(post,mumin):
    return (post[None,:]*(1-norm.cdf((mumin[:,None]-mat_mean[None,:])/mat_sd[None,:]))).sum(1)
preds={k:[] for k in ["fixed","appearance","sound","sound_modal","oracle"]}; Y=[]; MAT=[]; per_obj=[]
for r in rows:
    o=r["obj"]; P,Nm=c.sample_surface(o["shape"],rng=rng); g,mumin=c.sample_grasps(P,Nm,rng,200)
    y=(r["mu"]>=mumin).astype(int); Y.append(y); MAT+= [r["mat"]]*len(y)
    preds["fixed"].append(np.clip(0.5+(0.5-mumin),0,1))
    preds["appearance"].append(P_mix(look_post(r["mi"]),mumin))
    preds["sound"].append(1-norm.cdf((mumin-r["m"])/r["s"]))
    preds["sound_modal"].append(P_mix(r["pf"],mumin))
    preds["oracle"].append(P_mix(np.eye(7)[r["mi"]],mumin))
    per_obj.append((r,mumin,y))
Y=np.concatenate(Y); MAT=np.array(MAT)
res={}
for k,v in preds.items():
    p=np.concatenate(v); d=p>=0.5
    res[k]=dict(acc=float((d==Y).mean()),auroc=float(roc_auc_score(Y,p)),false_safe=float(((d==1)&(Y==0)).sum()/max(d.sum(),1)),
                per_mat={m:float(((d==Y)[MAT==m]).mean()) for m in c.MATS}, fs_mat={m:float((((d==1)&(Y==0))[MAT==m]).sum()/max(d[MAT==m].sum(),1)) for m in c.MATS})
# constrained trials: k=5 reachable grasps, choose max P, execute if P>=thr
def trials(k,thr,nt=200):
    out={}
    for name in preds:
        ex=succ=0; tot=0
        for oi,(r,mumin,y) in enumerate(per_obj):
            p=preds[name][oi]
            for _ in range(nt):
                idx=rng.choice(len(p),5,replace=False); b=idx[p[idx].argmax()]; tot+=1
                if p[b]>=thr: ex+=1; succ+=y[b]
        out[name]=dict(attempt=ex/tot,slip_rate=(ex-succ)/max(ex,1),success_overall=succ/tot)
    return out
res["trials_0.5"]=trials(5,0.5); res["trials_0.9"]=trials(5,0.9)
res["mu_mae"]=dict(fixed=mae_fixed,appearance=mae_look,sound=mae,sound_modal=float(np.mean([abs((r["pf"]*mat_mean).sum()-r["mu"]) for r in rows])),oracle=mae_oracle); res["mat_acc_sound"]=acc_mat; res["mat_acc_fused"]=float(np.mean([r["pf"].argmax()==r["mi"] for r in rows])); res["mat_acc_modal"]=float(np.mean([r["pmod"].argmax()==r["mi"] for r in rows]))
res["n_test_objects"]=len(rows); res["n_grasps"]=int(len(Y)); res["frac_hold"]=float(Y.mean())
json.dump(res,open("res_main.json","w"),indent=1,default=float)
np.save("conf.npy",conf)
import pickle; pickle.dump(dict(rows=[{k:v for k,v in r.items() if k!="obj"} for r in rows],mumins=[m for _,m,_ in per_obj]),open("rows.pkl","wb"))
print(json.dumps({k:(v if not isinstance(v,dict) else {kk:vv for kk,vv in v.items() if kk not in('per_mat','fs_mat')}) for k,v in res.items()},indent=1,default=float))
