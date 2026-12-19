import numpy as np, torch, json, math, common as c, pickle
from scipy.stats import norm
import exp_main_net as E
torch.manual_seed(5); rng=np.random.default_rng(11)
net=E.Net(); net.load_state_dict(torch.load("net.pt")); net.eval()
shape=dict(a=0.04,b=0.04,c=0.035,e1=0.35,e2=1.0)
bowls={}
for m in ["glass","ceramic"]:
    o=c.make_object(rng,m); o["shape"]=shape; o["f"]=o["f"]  # same geometry, different material
    xs=[c.synth(rng,o) for _ in range(3)]
    with torch.no_grad(): lo,mm,ss,_=net(torch.stack([c.logmel(x) for x in xs])[:,None])
    pm=torch.softmax(lo,1).mean(0).numpy()
    bowls[m]=dict(true_mu=o["mu"],p_glass=float(pm[c.MATS.index("glass")]),pred_mu=float(mm.mean()),pred_sd=float(math.sqrt((ss**2).mean()+mm.var(unbiased=False))),x=xs[0].tolist())
target=max(bowls,key=lambda k:bowls[k]["p_glass"])
b=bowls[target]
P,N=c.sample_surface(shape,rng=rng); g,mumin=c.sample_grasps(P,N,rng,300)
Pf=1-norm.cdf((mumin-b["pred_mu"])/b["pred_sd"])
fixed_ok=mumin<=0.5; sound_ok=Pf>=0.9; holds=b["true_mu"]>=mumin
res=dict(target=target,bowls={k:{kk:v for kk,v in d.items() if kk!="x"} for k,d in bowls.items()},
 n_grasps=len(mumin),fixed_accept=int(fixed_ok.sum()),fixed_slip=int((fixed_ok&~holds).sum()),sound_accept=int(sound_ok.sum()),sound_slip=int((sound_ok&~holds).sum()),
 best_grasp_mu_min=float(mumin[Pf.argmax()]),best_grasp_P=float(Pf.max()))
json.dump(res,open("res_demo.json","w"),indent=1)
pickle.dump(dict(bowls=bowls,P=P,g=g,mumin=mumin,Pf=Pf,holds=holds),open("demo.pkl","wb"))
print(json.dumps(res,indent=1))
