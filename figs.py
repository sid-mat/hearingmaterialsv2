import numpy as np, json, math, pickle, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import common as c, torch
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
TEAL="#0F766E"; GREY="#9CA3AF"; ORANGE="#D97706"; BLUE="#2563EB"; INK="#1F2933"
NAMES={"fixed":"Fixed μ = 0.5","appearance":"Appearance proxy","sound":"Sound (learned net)","sound_modal":"Sound (net + modal fit)","oracle":"True material (bound)"}
COL={"fixed":GREY,"appearance":"#7C8DB0","sound":"#5FB3A9","sound_modal":TEAL,"oracle":INK}
R=json.load(open("res_main.json")); M=json.load(open("res_modal.json")); F=json.load(open("res_refine.json")); D=json.load(open("res_demo.json"))
# 1 spectrograms
rng=np.random.default_rng(2); fig,ax=plt.subplots(1,7,figsize=(14,2.4),sharey=True)
for i,m in enumerate(c.MATS):
    o=c.make_object(rng,m); o["f"]=o["f"]*(400/o["f"][0]) if m not in("plastic","polycarbonate","wood") else o["f"]
    x=c.synth(rng,o); S=torch.stft(torch.tensor(x),512,64,window=torch.hann_window(512),return_complex=True).abs()
    ax[i].imshow(20*np.log10(S.numpy()+1e-5),origin="lower",aspect="auto",extent=[0,c.N/c.SR,0,c.SR/2000],vmin=-60,vmax=40,cmap="magma")
    ax[i].set_title(m,fontsize=10); ax[i].set_xlabel("time (s)")
ax[0].set_ylabel("freq (kHz)"); plt.tight_layout(); plt.savefig("figs/fig_sounds.png",dpi=170); plt.close()
# 2 v2 pipeline diagram
fig,ax=plt.subplots(figsize=(12,3.4)); ax.axis("off"); ax.set_xlim(0,12); ax.set_ylim(-0.1,3.4)
def box(x,y,w,h,t,fc="#ECF5F4",ec=TEAL):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.05,rounding_size=0.12",fc=fc,ec=ec,lw=1.4)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=9.5,color=INK)
def arr(x1,y1,x2,y2): ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="->",color=INK,lw=1.3))
box(0.1,1.2,1.5,1.0,"Tap the object\n(impact audio)")
box(2.1,2.0,2.4,1.0,"PhysicsAudioNet v2\nmaterial head + μ head\n(learned, end to end)")
box(2.0,0.25,2.6,1.1,"Differentiable modal fit\nf_k, d_k, τ fitted by\ngradient descent")
box(5.0,1.2,1.9,1.0,"Fused friction belief\np(μ | tap)")
box(5.0,0.1,1.9,0.8,"Object mesh /\n3D Gaussians",fc="#F3F4F6",ec=GREY)
box(7.4,1.2,2.0,1.0,"Grasp sampler\nμ_min(g) = tan θ_max")
box(9.9,1.2,2.0,1.0,"P(force closure)\n= P(μ ≥ μ_min(g))\nrank / refine grasp",fc="#FDF3E3",ec=ORANGE)
arr(1.6,1.9,2.1,2.4); arr(1.6,1.5,2.1,0.9); arr(4.5,2.4,5.0,1.9); arr(4.5,0.8,5.0,1.5); arr(6.9,1.7,7.4,1.7); arr(9.4,1.7,9.9,1.7); arr(6.9,0.4,7.6,1.2)
ax.annotate("",(8.4,2.25),(10.9,2.25),arrowprops=dict(arrowstyle="->",color=ORANGE,lw=1.2,ls="--",connectionstyle="arc3,rad=0.35"))
ax.text(9.65,2.95,"gradient ascent on contacts",ha="center",fontsize=8.5,color=ORANGE)
plt.savefig("figs/fig_v2_pipeline.png",dpi=170,bbox_inches="tight"); plt.close()
# 3 force closure concept
fig,ax=plt.subplots(figsize=(6,3.4)); ax.set_aspect("equal"); ax.axis("off")
t=np.linspace(0,2*np.pi,200); ax.fill(1.3*np.cos(t),0.8*np.sin(t),color="#E5E7EB",ec=INK)
A_,B_=1.3,0.8
def pt(tt): p=np.array([A_*math.cos(tt),B_*math.sin(tt)]); n=-np.array([p[0]/A_**2,p[1]/B_**2]); return p,n/np.linalg.norm(n)
(c1,n1),(c2,n2)=pt(math.pi+0.12),pt(0.25)
for p,inward in [(c1,n1),(c2,n2)]:
    for mu,colr in [(0.58,ORANGE),(0.26,BLUE)]:
        a=math.atan(mu); L=1.0
        Rot=lambda g: np.array([[math.cos(g),-math.sin(g)],[math.sin(g),math.cos(g)]])
        ax.add_patch(Polygon([p,p+Rot(a)@inward*L,p+Rot(-a)@inward*L],alpha=0.25,color=colr,lw=0))
ax.plot([c1[0],c2[0]],[c1[1],c2[1]],color=INK,lw=1.6); ax.plot(*c1,"ko",ms=6); ax.plot(*c2,"ko",ms=6)
ax.text(-0.35,0.42,"grasp axis",fontsize=8.5,color=INK)
ax.text(0,-1.05,"Friction cones: half-angle arctan μ. Orange: wood (μ≈0.58), blue: glass (μ≈0.26).\nThe grasp holds (force closure) when the axis lies inside both cones: μ ≥ μ_min = tan θ_max.",ha="center",fontsize=8)
ax.set_ylim(-1.3,0.95)
plt.savefig("figs/fig_fc_concept.png",dpi=170,bbox_inches="tight"); plt.close()
# 4 metrics bars
keys=["fixed","appearance","sound","sound_modal","oracle"]
fig,ax=plt.subplots(1,3,figsize=(12,3.6))
for a,(met,lab) in zip(ax,[("acc","Accuracy (↑)"),("auroc","AUROC (↑)"),("false_safe","False-safe rate (↓)")]):
    v=[R[k][met] for k in keys]; b=a.bar(range(5),v,color=[COL[k] for k in keys])
    for i,x in enumerate(v): a.text(i,x+0.01,f"{x:.2f}",ha="center",fontsize=8.5)
    a.set_xticks(range(5)); a.set_xticklabels(["Fixed\nμ=0.5","Appear-\nance","Sound\n(net)","Sound\n(net+modal)","True\nmaterial"],fontsize=8); a.set_title(lab)
    if met!="false_safe": a.set_ylim(0.7,1.0)
plt.tight_layout(); plt.savefig("figs/fig_fc_metrics.png",dpi=170); plt.close()
# 5 per material false safe
fig,ax=plt.subplots(figsize=(9,3.2)); w=0.27
for i,k in enumerate(["fixed","sound_modal","oracle"]):
    v=[R[k]["fs_mat"][m] for m in c.MATS]; ax.bar(np.arange(7)+(i-1)*w,v,w,color=COL[k],label=NAMES[k])
ax.set_xticks(range(7)); ax.set_xticklabels([f"{m}\n(μ≈{c.PROPS[m]['mu'][0]:.2f})" for m in c.MATS],fontsize=8.5); ax.set_ylabel("false-safe rate"); ax.legend(frameon=False,fontsize=8.5)
plt.tight_layout(); plt.savefig("figs/fig_permat.png",dpi=170); plt.close()
# 6 trials
fig,ax=plt.subplots(figsize=(5.5,3.6))
for k in keys:
    for thr,mk in [("0.5","o"),("0.9","s")]:
        if k=="fixed" and thr=="0.9": continue
        t=R["trials_"+thr][k]; ax.scatter(t["attempt"],t["slip_rate"],color=COL[k],marker=mk,s=60,label=NAMES[k] if thr=="0.5" else None)
ax.set_xlabel("fraction of trials where a grasp is attempted"); ax.set_ylabel("slip rate of attempted grasps"); ax.legend(frameon=False,fontsize=7.5); ax.set_title("○ act if P ≥ 0.5   □ act if P ≥ 0.9",fontsize=9)
plt.tight_layout(); plt.savefig("figs/fig_trials.png",dpi=170); plt.close()
# 7 modal eta recovery
z=np.load("modal.npz"); fig,ax=plt.subplots(figsize=(5,3.6))
for i,m in enumerate(c.MATS):
    s=z["labels"]==i; ax.scatter(np.log10(z["etas_true"][s]),z["feats"][s,0]/math.log(10),s=14,label=m)
ax.set_xlabel("true loss factor, log10 η"); ax.set_ylabel("fitted log10 η"); ax.legend(fontsize=7,frameon=False,ncol=2); ax.set_title(f"Damping recovered by gradient descent (r = {M['eta_log_corr']:.2f})",fontsize=9.5)
plt.tight_layout(); plt.savefig("figs/fig_modal.png",dpi=170); plt.close()
# 8 refinement
ex=F["example"]; h=np.array(ex["hist"]); fig,ax=plt.subplots(1,2,figsize=(10,3.2))
ax[0].plot(h[:,0],h[:,1],color=TEAL,label="μ_min of grasp"); ax[0].axhline(0.26,ls="--",color=BLUE,lw=1,label="predicted μ (glass)"); ax[0].set_xlabel("gradient step"); ax[0].legend(frameon=False,fontsize=8,loc="center right")
a2=ax[0].twinx(); a2.plot(h[:,0],h[:,2],color=ORANGE); a2.set_ylabel("P(force closure)",color=ORANGE)
r=F["res"]; x=np.arange(2)
ax[1].bar(x-0.18,[r["glass"]["frac_P90_before"],r["wood"]["frac_P90_before"]],0.36,color=GREY,label="sampled grasp")
ax[1].bar(x+0.18,[r["glass"]["frac_P90_after"],r["wood"]["frac_P90_after"]],0.36,color=TEAL,label="after refinement")
ax[1].set_xticks(x); ax[1].set_xticklabels(["glass belief","wood belief"]); ax[1].set_ylabel("fraction with P ≥ 0.9"); ax[1].legend(frameon=False,fontsize=8)
plt.tight_layout(); plt.savefig("figs/fig_refine.png",dpi=170); plt.close()
# 9 demo
dp=pickle.load(open("demo.pkl","rb")); fig=plt.figure(figsize=(13,4))
for i,m in enumerate(["glass","ceramic"]):
    a=fig.add_axes([0.05+i*0.29,0.14,0.24,0.7]); x=np.array(dp["bowls"][m]["x"]); S=torch.stft(torch.tensor(x),512,64,window=torch.hann_window(512),return_complex=True).abs()
    a.imshow(20*np.log10(S.numpy()+1e-5),origin="lower",aspect="auto",extent=[0,c.N/c.SR,0,c.SR/2000],vmin=-60,vmax=40,cmap="magma")
    b=D["bowls"][m]; a.set_title(f"bowl {i+1} tap: P(glass) = {b['p_glass']:.2f}\npredicted μ = {b['pred_mu']:.2f} ± {b['pred_sd']:.2f}",fontsize=9); a.set_xlabel("time (s)"); a.set_ylabel("kHz")
a=fig.add_axes([0.62,0.0,0.38,1.0],projection="3d"); P=dp["P"]; a.scatter(P[:,0],P[:,1],P[:,2],s=1,c="#CBD5E1")
g=dp["g"]; Pf=dp["Pf"]; best=np.argsort(-Pf)[:1]; bad=np.where((dp["mumin"]<=0.5)&(~dp["holds"]))[0][:1]
for idx,colr,lab in [(best,TEAL,"chosen: P≈1.0"),(bad,"#DC2626","fixed-μ accepts, slips")]:
    if len(idx)==0: continue
    i,j=g[idx[0]]; a.plot([P[i,0],P[j,0]],[P[i,1],P[j,1]],[P[i,2],P[j,2]],color=colr,lw=2.5,label=lab)
a.legend(fontsize=7.5,loc="upper left"); a.set_axis_off(); a.set_title(f"grasp on {D['target']} bowl",fontsize=9)
plt.savefig("figs/fig_demo.png",dpi=170); plt.close()
print("figs done")
