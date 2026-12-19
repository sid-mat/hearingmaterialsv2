import numpy as np, torch, json, math, common as c
from torch.distributions import Normal
torch.set_num_threads(1); rng=np.random.default_rng(3); torch.manual_seed(3)
def theta_pair(p1,n1,p2,n2):
    a=(p2-p1); L=a.norm(dim=-1,keepdim=True); a=a/L
    t1=torch.acos(torch.clamp(-(n1*a).sum(-1),-0.999,0.999)); t2=torch.acos(torch.clamp((n2*a).sum(-1),-0.999,0.999))
    return t1,t2,L.squeeze(-1)
def refine(s,u0,m,sd,steps=150):
    u=torch.tensor(u0,dtype=torch.float32,requires_grad=True); opt=torch.optim.Adam([u],0.03); hist=[]
    for it in range(steps+1):
        p1,n1=c.sq_point(s,u[0],u[1]); p2,n2=c.sq_point(s,u[2],u[3])
        t1,t2,L=theta_pair(p1,n1,p2,n2)
        tmax=0.05*torch.logsumexp(torch.stack([t1,t2])/0.05,0)
        mumin=torch.tan(torch.clamp(tmax,0,1.45))
        P=Normal(0.,1.).cdf((m-mumin)/sd)
        loss=-torch.log(P+1e-6)+400*torch.relu(L-c.W)**2+400*torch.relu(0.012-L)**2
        if it%10==0 or it==steps: hist.append((it,float(torch.tan(torch.maximum(t1,t2))),float(P),float(L)))
        if it==steps: break
        opt.zero_grad(); loss.backward(); opt.step()
    return hist,u.detach().numpy()
out=[]; example=None
for k in range(20):
    s={kk:(torch.tensor(v,dtype=torch.float32)) for kk,v in c.make_object(rng,"glass")["shape"].items()}
    eta=rng.uniform(-1.4,1.4,3000); om=rng.uniform(-np.pi,np.pi,3000)
    p,n=c.sq_point(s,torch.tensor(eta,dtype=torch.float32),torch.tensor(om,dtype=torch.float32)); p=p.numpy(); n=n.numpy()
    cnt=0
    for _ in range(20000):
        i,j=rng.integers(3000,size=2); d=p[j]-p[i]; L=np.linalg.norm(d)
        if not (0.015<L<c.W): continue
        a=d/L; th=max(np.degrees(np.arccos(np.clip(-(n[i]@a),-1,1))),np.degrees(np.arccos(np.clip(n[j]@a,-1,1))))
        if 18<th<40:
            for name,(m,sd) in {"glass":(0.26,0.06),"wood":(0.58,0.09)}.items():
                h,uf=refine(s,[eta[i],om[i],eta[j],om[j]],m,sd)
                out.append(dict(shape=k,mat=name,mu0=h[0][1],mu1=h[-1][1],P0=h[0][2],P1=h[-1][2],L1=h[-1][3]))
                if example is None and name=="glass": example=dict(hist=h,shape={kk:float(v) for kk,v in s.items()},u0=[eta[i],om[i],eta[j],om[j]],u1=uf.tolist())
            cnt+=1
            if cnt==5: break
res={}
for name in ["glass","wood"]:
    r=[o for o in out if o["mat"]==name]
    res[name]=dict(n=len(r),mu_min_before=float(np.median([o["mu0"] for o in r])),mu_min_after=float(np.median([o["mu1"] for o in r])),
        P_before=float(np.mean([o["P0"] for o in r])),P_after=float(np.mean([o["P1"] for o in r])),
        frac_P90_before=float(np.mean([o["P0"]>=0.9 for o in r])),frac_P90_after=float(np.mean([o["P1"]>=0.9 for o in r])),width_ok=float(np.mean([o["L1"]<=c.W+1e-3 for o in r])))
json.dump(dict(res=res,example=example),open("res_refine.json","w"),indent=1)
print(json.dumps(res,indent=1))
