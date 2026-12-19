# Extra analyses on the saved test-set predictions (rows.pkl from exp_main.py). Deterministic (seeded).
import pickle, json, numpy as np, common as c
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
rng=np.random.default_rng(123)
d=pickle.load(open("rows.pkl","rb")); rows=d["rows"]; MUM=d["mumins"]
mm=np.array([c.PROPS[m]["mu"][0] for m in c.MATS]); sd=np.array([c.PROPS[m]["mu"][1] for m in c.MATS])
groups={}
for m in c.MATS: groups.setdefault(c.LOOK[m],[]).append(c.MATS.index(m))
def look(mi): g=groups[c.LOOK[c.MATS[mi]]]; p=np.zeros(7); p[g]=1/len(g); return p
def mix(post,mu): return (post[None]*(1-norm.cdf((mu[:,None]-mm)/sd))).sum(1)
POP=float(mm.mean())
def preds(r,mu):
    lp=look(r["mi"]); fv=r["pf"]*(lp>0); fv=fv/fv.sum() if fv.sum()>0 else lp
    return {"fixed_0.5":np.clip(1-mu,0,1)+0*mu if False else np.clip(0.5+(0.5-mu),0,1),
            "fixed_pop":np.clip(0.5+(POP-mu),0,1),
            "dexnet_N(0.5,0.1)":1-norm.cdf((mu-0.5)/0.1),
            "prior_mixture":mix(np.ones(7)/7,mu),
            "appearance":mix(lp,mu),
            "sound_head":1-norm.cdf((mu-r["m"])/r["s"]),
            "sound_net_matpost":mix(r["pm"],mu),
            "sound_modal":mix(r["pf"],mu),
            "sound_plus_appearance":mix(fv,mu),
            "oracle":mix(np.eye(7)[r["mi"]],mu)}
P={};Y=[];OBJ=[]
for oi,(r,mu) in enumerate(zip(rows,MUM)):
    p=preds(r,mu)
    for k,v in p.items(): P.setdefault(k,[]).append(v)
    Y.append((r["mu"]>=mu).astype(int)); OBJ.append(np.full(len(mu),oi))
Yc=np.concatenate(Y); O=np.concatenate(OBJ)
def metrics(p,y):
    dd=p>=0.5; return dict(acc=float((dd==y).mean()),auroc=float(roc_auc_score(y,p)),false_safe=float(((dd==1)&(y==0)).sum()/max(dd.sum(),1)))
def ece(p,y,nb=10):
    b=np.minimum((p*nb).astype(int),nb-1); e=0
    for i in range(nb):
        s=b==i
        if s.any(): e+=s.mean()*abs(p[s].mean()-y[s].mean())
    return float(e)
out={"majority_class_acc":float(1-Yc.mean()),"population_mean_mu":POP,"methods":{}}
nobj=len(rows)
for k in P:
    pc=np.concatenate(P[k]); m=metrics(pc,Yc); m["ece"]=ece(pc,Yc)
    # bootstrap over objects
    bs={"acc":[],"false_safe":[]}
    for _ in range(1000):
        idx=rng.integers(nobj,size=nobj); pp=np.concatenate([P[k][i] for i in idx]); yy=np.concatenate([Y[i] for i in idx])
        mb=metrics(pp,yy) if len(np.unique(yy))>1 else None
        if mb: bs["acc"].append(mb["acc"]); bs["false_safe"].append(mb["false_safe"])
    m["acc_ci95"]=[float(np.percentile(bs["acc"],2.5)),float(np.percentile(bs["acc"],97.5))]
    m["false_safe_ci95"]=[float(np.percentile(bs["false_safe"],2.5)),float(np.percentile(bs["false_safe"],97.5))]
    out["methods"][k]=m
# paired bootstrap: sound_modal vs appearance and vs oracle false-safe difference
def paired(a,b):
    diffs=[]
    for _ in range(1000):
        idx=rng.integers(nobj,size=nobj); yy=np.concatenate([Y[i] for i in idx])
        fa=metrics(np.concatenate([P[a][i] for i in idx]),yy)["false_safe"]; fb=metrics(np.concatenate([P[b][i] for i in idx]),yy)["false_safe"]
        diffs.append(fa-fb)
    return [float(np.percentile(diffs,2.5)),float(np.percentile(diffs,97.5))]
out["paired_fs_diff_ci95"]={"sound_modal_minus_appearance":paired("sound_modal","appearance"),"sound_modal_minus_prior":paired("sound_modal","prior_mixture"),
    "sound_plus_appearance_minus_oracle":paired("sound_plus_appearance","oracle"),"sound_modal_minus_fixed_pop":paired("sound_modal","fixed_pop")}
# trials with common random subsets, threshold sweeps
NT=200; subsets=[[rng.choice(len(MUM[oi]),5,replace=False) for _ in range(NT)] for oi in range(nobj)]
def trial_curve(k,thrs):
    res=[]
    for t in thrs:
        ex=su=tot=0
        for oi in range(nobj):
            p=P[k][oi]; y=Y[oi]
            for idx in subsets[oi]:
                b=idx[p[idx].argmax()]; tot+=1
                if p[b]>=t: ex+=1; su+=y[b]
        res.append((ex/tot,(ex-su)/max(ex,1),su/tot))
    return np.array(res)
thr=np.linspace(0,1,201)
curves={k:trial_curve(k,thr) for k in ["fixed_0.5","prior_mixture","appearance","sound_modal","oracle"]}
def slip_at(k,att):
    cv=curves[k]; o=np.argsort(cv[:,0]); return float(np.interp(att,cv[o,0],cv[o,1]))
out["matched_attempt"]={}
for att in [0.40,0.55,0.635]:
    out["matched_attempt"][f"{att:.3f}"]={k:slip_at(k,att) for k in curves}
out["trials_at_0.5"]={k:dict(zip(["attempt","slip","success"],[float(x) for x in trial_curve(k,[0.5])[0]])) for k in ["fixed_0.5","prior_mixture","sound_modal","oracle"]}
out["mu_mae_extra"]=dict(net_matpost=float(np.mean([abs((r["pm"]*mm).sum()-r["mu"]) for r in rows])),prior=float(np.mean([abs(mm.mean()-r["mu"]) for r in rows])))
json.dump(out,open("res_analysis.json","w"),indent=1)
np.savez("curves.npz",**{k:v for k,v in curves.items()})
for k,m in out["methods"].items(): print(f"{k:24s} acc {m['acc']:.3f} {np.round(m['acc_ci95'],3)} auroc {m['auroc']:.3f} fs {m['false_safe']:.3f} {np.round(m['false_safe_ci95'],3)} ece {m['ece']:.3f}")
print("majority",out["majority_class_acc"],"pop mu",POP)
print(json.dumps(out["paired_fs_diff_ci95"],indent=0)); print(json.dumps(out["matched_attempt"],indent=0)); print(json.dumps(out["trials_at_0.5"],indent=0))
