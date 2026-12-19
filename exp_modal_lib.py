import numpy as np, torch, json, math, time, common as c
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
torch.set_num_threads(2); 
NF=1024; HOP=256; KF=6
win=torch.hann_window(NF)
fr=torch.fft.rfftfreq(NF,1/c.SR)
def spec(x): return torch.stft(torch.as_tensor(x),NF,HOP,window=win,return_complex=True).abs()
T=spec(np.zeros(c.N,dtype=np.float32)).shape[1]; tt=torch.arange(T)*HOP/c.SR
def fit(x,steps=250):
    S=spec(x); S=S/S.max(); logS=torch.log(S+1e-4)
    # init: peak picking on first frames
    prof=S[:,:3].mean(1).numpy(); pk=[]
    for i in np.argsort(-prof):
        if fr[i]<40: continue
        if all(abs(i-j)>4 for j in pk): pk.append(i)
        if len(pk)==KF: break
    f=torch.tensor(fr[pk].numpy(),requires_grad=True)
    logd=torch.full((KF,),math.log(30.),requires_grad=True)
    logA=torch.tensor(np.log(prof[pk]+1e-4),dtype=torch.float32,requires_grad=True)
    logtau=torch.tensor(math.log(4e-4),requires_grad=True); logfloor=torch.tensor(-7.,requires_grad=True)
    bw=torch.tensor(2.0*c.SR/NF)
    opt=torch.optim.Adam([f,logd,logA,logtau,logfloor],0.05)
    for it in range(steps):
        tau=torch.exp(logtau)
        H=torch.abs(torch.cos(math.pi*fr*tau))/(1+(2*fr*tau)**2)+1e-3  # half-sine pulse magnitude (approx)
        peaks=torch.exp(-0.5*((fr[:,None]-f[None,:])/bw)**2)          # F x K
        env=torch.exp(logA[:,None]-torch.exp(logd)[:,None]*tt[None,:])   # K x T
        M=(peaks@env)*H[:,None]+torch.exp(logfloor)
        loss=((torch.log(M+1e-4)-logS)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    d=torch.exp(logd).detach().numpy(); ff=f.detach().numpy(); A=logA.detach().numpy()
    order=np.argsort(-A)[:4]
    eta=np.median(d[order]/(math.pi*np.maximum(ff[order],20)))
    return dict(eta=float(eta),tau=float(torch.exp(logtau).detach()),f1=float(np.min(ff[order])),loss=float(loss),d=d,f=ff)
