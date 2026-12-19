import numpy as np, torch, math
SR=16000; N=6000  # 0.375 s
MATS=["ceramic","glass","wood","plastic","iron","polycarbonate","steel"]
# E [GPa], rho [kg/m3], loss factor eta (median), contact duration tau [ms], friction vs polymer pad (mean, sd)
PROPS={
 "ceramic":      dict(E=90, rho=2400, eta=0.0025, tau=0.18, mu=(0.42,0.07)),
 "glass":        dict(E=70, rho=2500, eta=0.0012, tau=0.15, mu=(0.26,0.06)),
 "wood":         dict(E=11, rho=600,  eta=0.015,  tau=0.90, mu=(0.58,0.09)),
 "plastic":      dict(E=2.3,rho=1050, eta=0.020,  tau=0.70, mu=(0.46,0.08)),
 "iron":         dict(E=110,rho=7200, eta=0.0050, tau=0.12, mu=(0.52,0.09)),
 "polycarbonate":dict(E=2.4,rho=1200, eta=0.012,  tau=0.60, mu=(0.38,0.07)),
 "steel":        dict(E=200,rho=7850, eta=0.0008, tau=0.10, mu=(0.30,0.07)),
}
LOOK={"glass":"clear","polycarbonate":"clear","steel":"metal","iron":"metal","ceramic":"glossy","plastic":"glossy","wood":"wood"}
K=10
def make_object(rng, mat):
    p=PROPS[mat]; L=rng.uniform(0.08,0.22); h=rng.uniform(0.002,0.007)
    v=math.sqrt(p["E"]*1e9/p["rho"])
    f0=0.45*v*h/L**2
    ratios=np.sort(np.cumsum(rng.uniform(0.35,1.1,K))+1.0)/1.0
    ratios=ratios/ratios[0]
    f=f0*ratios
    eta=p["eta"]*np.exp(rng.normal(0,0.25))
    mu=float(np.clip(rng.normal(*p["mu"]),0.08,1.2))
    shape=dict(a=rng.uniform(0.025,0.042),b=rng.uniform(0.025,0.042),c=rng.uniform(0.03,0.08),e1=rng.uniform(0.2,1.0),e2=rng.uniform(0.2,1.0))
    return dict(mat=mat,f=f,eta=eta,mu=mu,shape=shape,tau=p["tau"]*np.exp(rng.normal(0,0.15)))
def synth(rng,obj,noise_db=None):
    t=np.arange(N)/SR; f=obj["f"]; keep=f<SR*0.45
    A=np.abs(rng.normal(0,1,K))*np.exp(-0.15*np.arange(K))
    d=math.pi*obj["eta"]*f+rng.uniform(2,8)
    y=(A[keep,None]*np.exp(-d[keep,None]*t)*np.sin(2*math.pi*f[keep,None]*t+rng.uniform(0,6.28,(keep.sum(),1)))).sum(0)
    tau=obj["tau"]*1e-3; n=max(2,int(tau*SR)); pulse=np.sin(np.pi*np.arange(n)/n)
    y=np.convolve(y,pulse)[:N]
    y=y/(np.abs(y).max()+1e-9)
    snr=rng.uniform(20,40) if noise_db is None else noise_db
    y=y+rng.normal(0,1,N)*10**(-snr/20)*np.std(y)
    return (y*rng.uniform(0.3,1.0)).astype(np.float32)
def melbank(n_fft=512,n_mels=64,sr=SR):
    def hz2m(h): return 2595*np.log10(1+h/700)
    def m2hz(m): return 700*(10**(m/2595)-1)
    pts=m2hz(np.linspace(hz2m(20),hz2m(sr/2),n_mels+2)); bins=np.floor((n_fft+1)*pts/sr).astype(int)
    fb=np.zeros((n_mels,n_fft//2+1))
    for i in range(1,n_mels+1):
        l,c,r=bins[i-1],bins[i],bins[i+1]
        for k in range(l,c): fb[i-1,k]=(k-l)/max(c-l,1)
        for k in range(c,r): fb[i-1,k]=(r-k)/max(r-c,1)
    return torch.tensor(fb,dtype=torch.float32)
FB=melbank()
def logmel(x):
    x=torch.as_tensor(x); S=torch.stft(x,512,96,window=torch.hann_window(512),return_complex=True).abs()**2
    M=torch.matmul(FB,S); M=torch.log(M+1e-6)
    M=M-M.amax(dim=(-1,-2),keepdim=True)
    return M.clamp(min=-12)
# superquadric
def sgnpow(x,e): return torch.sign(x)*(torch.abs(x)+1e-9)**e
def sq_point(s,eta,om):
    ce,se,co,so=torch.cos(eta),torch.sin(eta),torch.cos(om),torch.sin(om)
    p=torch.stack([s["a"]*sgnpow(ce,s["e1"])*sgnpow(co,s["e2"]),s["b"]*sgnpow(ce,s["e1"])*sgnpow(so,s["e2"]),s["c"]*sgnpow(se,s["e1"])],-1)
    n=torch.stack([sgnpow(ce,2-s["e1"])*sgnpow(co,2-s["e2"])/s["a"],sgnpow(ce,2-s["e1"])*sgnpow(so,2-s["e2"])/s["b"],sgnpow(se,2-s["e1"])/s["c"]],-1)
    return p,n/n.norm(dim=-1,keepdim=True)
def sample_surface(s,n=2500,rng=None):
    eta=torch.tensor(rng.uniform(-np.pi/2,np.pi/2,n),dtype=torch.float32); om=torch.tensor(rng.uniform(-np.pi,np.pi,n),dtype=torch.float32)
    p,nn=sq_point(s,eta,om); return p.numpy(),nn.numpy()
W=0.085
def sample_grasps(P,Nm,rng,m=300):
    out=[]; tries=0
    while len(out)<m and tries<200:
        tries+=1; i=rng.integers(len(P),size=400); j=rng.integers(len(P),size=400)
        d=P[j]-P[i]; L=np.linalg.norm(d,axis=1); ok=(L>0.01)&(L<W)
        a=d/np.maximum(L[:,None],1e-9)
        t1=np.degrees(np.arccos(np.clip(-(Nm[i]*a).sum(1),-1,1))); t2=np.degrees(np.arccos(np.clip((Nm[j]*a).sum(1),-1,1)))
        th=np.maximum(t1,t2); ok&=th<38
        for k in np.where(ok)[0]: out.append((i[k],j[k],th[k]))
    out=out[:m]; th=np.array([o[2] for o in out])
    return np.array([o[:2] for o in out]),np.tan(np.radians(th))
