"""Report charts: labelled axes with units, visible y-scale, legends, 95%
confidence-interval error bars, a trend line over the bars to show direction.
Bars = magnitude; the connecting line = the trend."""
import json, os, matplotlib
from math import sqrt
from pathlib import Path
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 95% CI half-width = t(0.975, n-1) * sd / sqrt(n); every configuration has n=10.
N = 10; T95 = 2.262
def cis(sds): return [T95 * (s or 0) / sqrt(N) for s in sds]

ROOT = Path(__file__).resolve().parents[2]
OUT = f"{ROOT}/figures/report"; os.makedirs(OUT, exist_ok=True)
data = json.load(open(f"{OUT}/data.json"))
NVCLK = sorted(int(c) for c in data["nvidia"]["qwen-0.5b"])
from statistics import median

plt.rcParams.update({
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.family": "sans-serif", "figure.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.9,
    "axes.axisbelow": True, "xtick.color": "#333", "ytick.color": "#333", "xtick.labelsize": 11, "ytick.labelsize": 10.5,
    "axes.labelcolor": "#20242A",
})
INK="#20242A"; GREY="#C4CAD0"; DGREY="#7b8087"; EB="#8f959b"; BLUE="#0072B2"; ORANGE="#E69F00"; GREEN="#009E73"; ACC="#D55E00"
TREND="#5b6169"

def ygrid(ax): ax.grid(axis="y", alpha=0.25, linewidth=0.6, color="#cfcfcf"); ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
def lower_note(ax): ax.text(0.0, 1.02, "↓ lower is better", transform=ax.transAxes, fontsize=9.5, color="#8a8a8a", va="bottom")
def stats_note(ax): pass   # n and error-bar meaning stated once on the setup slide, not on every chart
def sd_of(d, f): return d.get(f) or 0
def save(fig, name): fig.savefig(f"{OUT}/{name}", bbox_inches="tight", facecolor="white", pad_inches=0.12); plt.close(fig)

def bars_with_trend(ax, x, y, sd, hi_idx, hi_color, width=0.6):
    cols = [hi_color if i == hi_idx else GREY for i in range(len(y))]
    ax.bar(x, y, width, yerr=sd, color=cols, capsize=3 if len(y) > 6 else 4, ecolor=EB, zorder=3, error_kw={"elinewidth": 1.2})
    ax.plot(x, y, "-o", color=TREND, lw=1.7, ms=4 if len(y) > 6 else 5, zorder=5)          # trend line over the bars
    fs = 7 if len(y) > 6 else 10
    for xi, v, s in zip(x, y, sd):
        ax.annotate(f"{v:.3f}", (xi, v + s), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=fs, color=INK)

# ---------- 01 compare (2 panels: bars + trend) ----------
m="qwen-0.5b"
apd=[data["apple"][m][t]["batch_cache"] for t in ("low","auto","high")]
nvc=NVCLK
nvd=[data["nvidia"][m][str(c)]["batch_cache"] for c in nvc]
ap=[d["jtok"] for d in apd]; aps=cis([sd_of(d,"jtok_sd") for d in apd])
nv=[d["jtok"] for d in nvd]; nvs=cis([sd_of(d,"jtok_sd") for d in nvd])
ymax=max(a+s for a,s in zip(ap+nv,aps+nvs))*1.2
fig,(a1,a2)=plt.subplots(1,2,figsize=(9.6,4.0),sharey=True)
def panel(ax,y,sd,labels,col,title,note,xlab):
    xs=list(range(len(y)))
    bars_with_trend(ax,xs,y,sd,y.index(min(y)),col,width=0.6 if len(y)<=3 else 0.72)
    ax.set_xticks(xs); ax.set_xticklabels(labels,fontsize=11.5 if len(y)<=3 else 8,rotation=0 if len(y)<=6 else 45); ax.set_xlim(-0.6,len(y)-0.4); ax.set_ylim(0,ymax)
    ax.set_xlabel(xlab,fontsize=11); ygrid(ax)
    ax.text(0.0,1.20,title,transform=ax.transAxes,fontsize=13,fontweight="bold",color=INK,va="bottom")
    ax.text(0.0,1.09,note,transform=ax.transAxes,fontsize=10.5,color=col,va="bottom")
panel(a1,ap,aps,["LPM","Auto","HPM"],BLUE,"Apple M4 Pro","lower clock, less energy","Power mode")
a1.set_ylabel("Energy per token  (J / token)",fontsize=11.5); lower_note(a1)
panel(a2,nv,nvs,[str(c) for c in nvc],ACC,"NVIDIA RTX 8000",f"lowest at {nvc[nv.index(min(nv))]} MHz, worse at both ends","GPU clock (MHz)")
save(fig,"01_compare.png")

# ---------- 02 nvidia frequency (full clock sweep -> one linear panel per model) ----------
models=[("qwen-0.5b",BLUE,"Qwen2.5-0.5B"),("qwen-1.5b",ORANGE,"Qwen2.5-1.5B"),("llama-1b",GREEN,"Llama-3.2-1B")]
ALLCLK=NVCLK
def nv_series(key, metric="jtok", variant="batch_cache"):
    xs=[];ys=[];sds=[]
    for c in ALLCLK:
        d=data["nvidia"][key].get(str(c),{}).get(variant,{})
        if d.get(metric) is not None:
            xs.append(c); ys.append(d[metric]); sds.append(sd_of(d,f"{metric}_sd"))
    return xs,ys,sds
# one linear panel per model: uniform y-ticks (a shared log axis made them read unevenly)
fig,axs=plt.subplots(1,3,figsize=(13.2,3.9))
for ax,(key,col,name) in zip(axs,models):
    xs,y,sd=nv_series(key); sd=cis(sd)
    if not xs: continue
    best=xs[y.index(min(y))]
    ax.axvspan(best-110,best+110,color=ACC,alpha=0.12,zorder=0)
    ax.errorbar(xs,y,yerr=sd,fmt="-o",color=col,ecolor=EB,elinewidth=1,capsize=3,ms=6,lw=2,zorder=3)
    for xi,v in zip(xs,y): ax.annotate(f"{v:.3f}",(xi,v),textcoords="offset points",xytext=(0,8),ha="center",fontsize=7,color=INK)
    ax.set_xticks(ALLCLK); ax.set_xticklabels(ALLCLK,fontsize=8,rotation=45); ax.set_xlim(150,2250)
    ax.set_ylim(0,max(y)*1.32)
    ax.set_xlabel("GPU clock (MHz)",fontsize=11)
    ax.set_ylabel("Energy per token  (J / token)",fontsize=10.5)
    ax.text(0.0,1.10,name,transform=ax.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
    ax.text(best,max(y)*1.20,f"lowest ~{best}",ha="center",fontsize=9.5,color=ACC,fontweight="bold")
    ygrid(ax); lower_note(ax)
save(fig,"02_nvidia_freq.png")

# ---------- batching (bars + trend) ----------
order=["single","seqs1","batch_no_cache","batch_cache"]; nice=["single","sequential","batch\nno cache","batch\n+cache"]
def batching(arch,mode,name):
    d=[data[arch]["qwen-0.5b"][mode][v] for v in order]
    vals=[x["jtok"] for x in d]; sd=cis([sd_of(x,"jtok_sd") for x in d]); xx=list(range(4))
    fig,ax=plt.subplots(figsize=(6.5,4.1))
    bars_with_trend(ax,xx,vals,sd,3,ACC,width=0.62)
    ax.set_xticks(xx); ax.set_xticklabels(nice,fontsize=10.5); ax.set_xlim(-0.6,3.6); ax.set_ylim(0,max(v+s for v,s in zip(vals,sd))*1.2)
    ax.set_xlabel("Workload configuration",fontsize=11.5); ax.set_ylabel("Energy per token  (J / token)",fontsize=11.5); ygrid(ax); lower_note(ax); stats_note(ax)
    ax.annotate(f"batching:\n{vals[0]/vals[3]:.0f}× less energy",(3,vals[3]),textcoords="offset points",xytext=(-16,46),ha="right",fontsize=10.5,color=ACC,fontweight="bold")
    save(fig,name)
batching("nvidia","900","03_nvidia_batching.png")
batching("apple","auto","05_apple_batching.png")

# ---------- 04 apple knob (grouped bars + trend line per model) ----------
fig,ax=plt.subplots(figsize=(6.6,4.1))
modes=["high","auto","low"]; xl=["HPM","Auto","LPM"]; xg=[0,1,2]; w=0.36
series=[("qwen-0.5b",BLUE,"Qwen2.5-0.5B",-w/2),("llama-1b",GREEN,"Llama-3.2-1B",+w/2)]
for key,col,name,off in series:
    d=[data["apple"][key][t]["batch_cache"] for t in modes]
    y=[x["jtok"] for x in d]; sd=cis([sd_of(x,"jtok_sd") for x in d])
    xs=[g+off for g in xg]
    ax.bar(xs,y,w,yerr=sd,color=col,capsize=3,ecolor=EB,alpha=0.92,label=name,zorder=3,error_kw={"elinewidth":1})
    ax.plot(xs,y,"-o",color=col,lw=1.6,ms=4,zorder=5)
    for x,v,s in zip(xs,y,sd): ax.annotate(f"{v:.3f}",(x,v+s),textcoords="offset points",xytext=(0,4),ha="center",fontsize=8.5,color=col)
ax.set_xticks(xg); ax.set_xticklabels(xl,fontsize=11.5); ax.set_xlim(-0.7,2.7); ax.set_ylim(0,0.135)
ax.set_xlabel("Power mode",fontsize=11.5); ax.set_ylabel("Energy per token  (J / token)",fontsize=11.5); ygrid(ax); lower_note(ax); stats_note(ax)
ax.annotate("LPM ≈ half of Auto",(0.5,0.126),ha="center",fontsize=10.5,color=ACC,fontweight="bold")
ax.legend(frameon=False,fontsize=9.5,loc="upper right")
save(fig,"04_apple_knob.png")

# ---------- 06 apple TTFT (bars) ----------
fig,ax=plt.subplots(figsize=(6.5,4.1))
d=[data["apple"]["qwen-0.5b"]["auto"][v] for v in ("batch_cache","batch_no_cache")]
tt=[x["ttft"] for x in d]; tsd=cis([sd_of(x,"ttft_sd") for x in d])
bars=ax.bar([0,1],tt,yerr=tsd,color=[GREY,ACC],width=0.5,capsize=5,ecolor=EB,zorder=3,error_kw={"elinewidth":1.3})
ax.plot([0,1],tt,"-o",color=TREND,lw=1.7,ms=5,zorder=5)
for i,(b,v) in enumerate(zip(bars,tt)): ax.text(b.get_x()+b.get_width()/2,v+tsd[i]+2.5,f"{v:.0f} ms",ha="center",fontsize=12,color=INK,fontweight="bold")
ax.set_xticks([0,1]); ax.set_xticklabels(["batch\n+cache","batch\nno cache"],fontsize=11)
ax.set_ylim(0,max(t+s for t,s in zip(tt,tsd))*1.22); ax.set_xlim(-0.7,1.7)
ax.set_xlabel("Workload configuration",fontsize=11.5); ax.set_ylabel("Time to first token, TTFT  (ms)",fontsize=11.5); ygrid(ax); lower_note(ax); stats_note(ax)
save(fig,"06_apple_ttft.png")

# ---------- 08 nvidia batch-size sweep (@900 MHz, sizes read from data) ----------
BS=sorted({int(k[1:]) for k in data["nvidia_batch"]["qwen-0.5b"] if k.startswith("b")})
fig,ax=plt.subplots(figsize=(6.6,4.1))
for key,col,name in [("qwen-0.5b",BLUE,"Qwen2.5-0.5B"),("qwen-1.5b",ORANGE,"Qwen2.5-1.5B"),("llama-1b",GREEN,"Llama-3.2-1B")]:
    dd=data["nvidia_batch"][key]
    y=[dd.get(f"b{b}",{}).get("jtok") for b in BS]; sd=cis([sd_of(dd.get(f"b{b}",{}),"jtok_sd") for b in BS])
    ax.errorbar(range(len(BS)),y,yerr=sd,fmt="-o",color=col,ecolor=col,elinewidth=1,capsize=3,ms=6,lw=2,label=name,zorder=3)
ax.set_yscale("log")
from matplotlib.ticker import FixedLocator, FuncFormatter
ax.yaxis.set_major_locator(FixedLocator([0.005,0.01,0.02,0.05,0.1,0.2,0.5]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}"))
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.set_xticks(range(len(BS))); ax.set_xticklabels(BS,fontsize=10.5); ax.set_xlim(-0.4,len(BS)-0.6)
ax.set_xlabel("Batch size (concurrent requests)",fontsize=11.5)
ax.set_ylabel("Energy per token  (J / token, log scale)",fontsize=11.5)
ax.grid(axis="both",alpha=0.22); ax.legend(frameon=False,fontsize=9.5,loc="upper center",ncol=3,bbox_to_anchor=(0.5,1.15))
ax.text(0.0,1.02,"↓ lower is better",transform=ax.transAxes,fontsize=9,color="#8a8a8a")
save(fig,"08_nvidia_batchsize.png")

# ---------- 07 nvidia energy / TTFT / latency across the clock sweep (batch_cache, qwen-0.5b) ----------
m="qwen-0.5b"; CK=NVCLK; K=len(CK)
E=[data["nvidia"][m][str(c)]["batch_cache"] for c in CK]
jt=[e["jtok"] for e in E]; jsd=cis([sd_of(e,"jtok_sd") for e in E])
tp=[e["tpot"] for e in E]; tpsd=cis([sd_of(e,"tpot_sd") for e in E])
tf=[e["ttft"] for e in E]; tfsd=cis([sd_of(e,"ttft_sd") for e in E])
bi=jt.index(min(jt))
fig,(e1,e3,e2)=plt.subplots(1,3,figsize=(13.6,3.9))
e3.axvline(bi,color=ACC,ls="--",lw=1.3,alpha=0.7)
e3.errorbar(range(K),tf,yerr=tfsd,fmt="-o",color=GREEN,ecolor=EB,capsize=3,lw=1.9,ms=6,zorder=3)
for i,v in enumerate(tf): e3.annotate(f"{v:.0f}",(i,v),textcoords="offset points",xytext=(0,7),ha="center",fontsize=7.5,color=INK)
e3.set_xticks(range(K)); e3.set_xticklabels(CK,fontsize=8,rotation=45); e3.set_ylim(0,max(tf)*1.45); e3.set_xlim(-0.5,K-0.5)
e3.set_ylabel("Time to first token, TTFT  (ms)",fontsize=11.5); e3.set_xlabel("GPU clock (MHz)",fontsize=11)
e3.text(0.0,1.11,"TTFT: flat above 450 MHz",transform=e3.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom"); ygrid(e3); lower_note(e3)
e1.axvspan(bi-0.4,bi+0.4,color=ACC,alpha=0.12,zorder=0)
e1.errorbar(range(K),jt,yerr=jsd,fmt="-o",color=ACC,ecolor=EB,capsize=3,lw=1.9,ms=6,zorder=3)
for i,v in enumerate(jt): e1.annotate(f"{v:.3f}",(i,v),textcoords="offset points",xytext=(0,7),ha="center",fontsize=7,color=INK)
e1.set_xticks(range(K)); e1.set_xticklabels(CK,fontsize=8,rotation=45); e1.set_ylim(0,max(jt)*1.28); e1.set_xlim(-0.5,K-0.5)
e1.set_ylabel("Energy per token  (J / token)",fontsize=11.5); e1.set_xlabel("GPU clock (MHz)",fontsize=11)
e1.text(0.0,1.11,f"Energy: U-shaped, lowest at {CK[bi]} MHz",transform=e1.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom"); ygrid(e1); lower_note(e1)
e2.axvline(bi,color=ACC,ls="--",lw=1.3,alpha=0.7)
e2.errorbar(range(K),tp,yerr=tpsd,fmt="-o",color=BLUE,ecolor=EB,capsize=3,lw=1.9,ms=6,zorder=3)
for i,v in enumerate(tp): e2.annotate(f"{v:.2f}",(i,v),textcoords="offset points",xytext=(0,7),ha="center",fontsize=7.5,color=INK)
e2.set_xticks(range(K)); e2.set_xticklabels(CK,fontsize=8,rotation=45); e2.set_ylim(0,max(tp)*1.32); e2.set_xlim(-0.5,K-0.5)
e2.set_ylabel("Time per output token, TPOT  (ms)",fontsize=11.5); e2.set_xlabel("GPU clock (MHz)",fontsize=11)
e2.text(0.0,1.11,"TPOT: most of the gain arrives by 900 MHz",transform=e2.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom"); ygrid(e2); lower_note(e2)
save(fig,"07_nvidia_tradeoff.png")

# ---------- 00 motivation (published figures: IEA Electricity 2024) ----------
fig,(m1,m2)=plt.subplots(1,2,figsize=(9.6,3.9))
yrs=["2022","2026\n(projected)"]; twh=[460,1000]
b=m1.bar([0,1],twh,0.6,color=[GREY,ACC],zorder=3)
for x,v in zip([0,1],twh): m1.annotate(f"{v}",(x,v),textcoords="offset points",xytext=(0,5),ha="center",fontsize=12,color=INK,fontweight="bold")
m1.annotate("more than\ndoubles",(0.08,770),ha="center",fontsize=11,color=ACC,fontweight="bold")
m1.set_xticks([0,1]); m1.set_xticklabels(yrs,fontsize=11); m1.set_xlim(-0.6,1.6); m1.set_ylim(0,1150)
m1.set_ylabel("Global data-centre electricity  (TWh / year)",fontsize=11)
m1.text(0.0,1.04,"Data centres are a fast-rising load",transform=m1.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
ygrid(m1)
q=[0.3,2.9]; ql=["Web\nsearch","LLM\nquery"]
m2.bar([0,1],q,0.6,color=[GREY,ACC],zorder=3)
for x,v in zip([0,1],q): m2.annotate(f"{v} Wh",(x,v),textcoords="offset points",xytext=(0,5),ha="center",fontsize=12,color=INK,fontweight="bold")
m2.annotate("about 10x\nper query",(0.08,2.0),ha="center",fontsize=11,color=ACC,fontweight="bold")
m2.set_xticks([0,1]); m2.set_xticklabels(ql,fontsize=11); m2.set_xlim(-0.6,1.6); m2.set_ylim(0,3.4)
m2.set_ylabel("Energy per request  (Wh)",fontsize=11)
m2.text(0.0,1.04,"And each LLM request is expensive",transform=m2.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
ygrid(m2)
save(fig,"00_motivation.png")

# ---------- 09 idle power (median of the measured IdleBaseline calibrations, whiskers = min..max) ----------
IA=data["idle"]["apple"]; I9=data["idle"]["nvidia"]["900"]; I21=data["idle"]["nvidia"]["2100"]
fig,ax=plt.subplots(figsize=(6.2,4.1))
idle=[median(IA),median(I9),median(I21)]; cols=[BLUE,ACC,ACC]
lo=[median(IA)-min(IA),median(I9)-min(I9),median(I21)-min(I21)]; hi=[max(IA)-median(IA),max(I9)-median(I9),max(I21)-median(I21)]
ax.bar([0,1,2],idle,0.55,color=cols,yerr=[lo,hi],capsize=4,ecolor=EB,zorder=3)
for x,v,h in zip([0,1,2],idle,hi):
    ax.annotate(f"{v:.0f} W" if v>=10 else f"{v:.1f} W",(x,v+h),textcoords="offset points",xytext=(0,5),ha="center",fontsize=12,color=INK,fontweight="bold")
ax.annotate(f"~{median(I9)/median(IA):.0f}x lower",(0.0,40),ha="left",fontsize=12,color=BLUE,fontweight="bold")
ax.set_xticks([0,1,2]); ax.set_xticklabels(["Apple\nM4 Pro",f"RTX 8000\n@900 MHz",f"RTX 8000\n@2100 MHz"],fontsize=11); ax.set_xlim(-0.6,2.6); ax.set_ylim(0,max(I21)*1.18)
ax.set_ylabel("Idle power  (W)",fontsize=11.5); ygrid(ax); lower_note(ax)
ax.text(0.0,1.08,f"median of {len(IA)} Apple and {len(I9)} NVIDIA calibrations per bar; whiskers span min to max",transform=ax.transAxes,fontsize=8.5,color="#8a8a8a",va="bottom")
save(fig,"09_idle_power.png")

# ---------- 10 apple energy-vs-latency tradeoff (batch_cache; the cost of LPM) ----------
modes=["high","auto","low"]; xl=["HPM","Auto","LPM"]; xg=[0,1,2]; w=0.26
pair=[("qwen-0.5b",BLUE,"Qwen2.5-0.5B",-w),("llama-1b",GREEN,"Llama-3.2-1B",0.0),("qwen-1.5b",ORANGE,"Qwen2.5-1.5B",+w)]
esave=[]; lsave=[]
fig,(t1,t2)=plt.subplots(1,2,figsize=(9.6,3.9))
for key,col,name,off in pair:
    _a=data["apple"][key]["auto"]["batch_cache"]; _l=data["apple"][key]["low"]["batch_cache"]
    esave.append(100*(1-_l["jtok"]/_a["jtok"])); lsave.append(100*(_l["tpot"]/_a["tpot"]-1))
    d=[data["apple"][key][t]["batch_cache"] for t in modes]
    xs=[g+off for g in xg]
    y=[x["jtok"] for x in d]; sd=cis([sd_of(x,"jtok_sd") for x in d])
    t1.bar(xs,y,w,yerr=sd,color=col,capsize=3,ecolor=EB,alpha=0.92,label=name,zorder=3,error_kw={"elinewidth":1})
    t1.plot(xs,y,"-o",color=col,lw=1.6,ms=4,zorder=5)
    for x,v,s in zip(xs,y,sd): t1.annotate(f"{v:.3f}",(x,v+s),textcoords="offset points",xytext=(0,4),ha="center",fontsize=8.5,color=col)
    p=[x["tpot"] for x in d]; psd=cis([sd_of(x,"tpot_sd") for x in d])
    t2.bar(xs,p,w,yerr=psd,color=col,capsize=3,ecolor=EB,alpha=0.92,label=name,zorder=3,error_kw={"elinewidth":1})
    t2.plot(xs,p,"-o",color=col,lw=1.6,ms=4,zorder=5)
    for x,v,s in zip(xs,p,psd): t2.annotate(f"{v:.2f}",(x,v+s),textcoords="offset points",xytext=(0,4),ha="center",fontsize=8.5,color=col)
for ax,lab,ymax in ((t1,"Energy per token  (J / token)",0.235),(t2,"Time per output token, TPOT  (ms)",13.5)):
    ax.set_xticks(xg); ax.set_xticklabels(xl,fontsize=11.5); ax.set_xlim(-0.7,2.7); ax.set_ylim(0,ymax)
    ax.set_xlabel("Power mode",fontsize=11); ax.set_ylabel(lab,fontsize=11.5); ygrid(ax); lower_note(ax)
t1.text(0.0,1.11,f"Energy: LPM saves {min(esave):.0f}-{max(esave):.0f}%",transform=t1.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
t2.text(0.0,1.11,f"Latency: LPM costs {min(lsave):.0f}-{max(lsave):.0f}%",transform=t2.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
t1.legend(frameon=False,fontsize=9.5,loc="upper right")
save(fig,"10_apple_tradeoff.png")

# ---------- 11 batching, Apple vs NVIDIA on one shared scale ----------
VK=["single","seqs1","batch_no_cache","batch_cache"]; VL=["single","sequential","batch\nno cache","batch\n+cache"]
ap=[data["apple"]["qwen-0.5b"]["auto"][v] for v in VK]
nv=[data["nvidia"]["qwen-0.5b"]["900"][v] for v in VK]
fig,(c1,c2)=plt.subplots(1,2,figsize=(9.6,3.9),sharey=True)
for ax,d,title in ((c1,ap,"Apple M4 Pro"),(c2,nv,"NVIDIA RTX 8000")):
    y=[x["jtok"] for x in d]; sd=cis([sd_of(x,"jtok_sd") for x in d])
    bars_with_trend(ax,range(4),y,sd,3,ACC,width=0.58)
    ax.set_xticks(range(4)); ax.set_xticklabels(VL,fontsize=10.5); ax.set_xlim(-0.6,3.6)
    ax.set_xlabel("Workload configuration",fontsize=11)
    ax.text(0.0,1.11,title,transform=ax.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
    ygrid(ax)
    fold=y[1]/y[3] if y[3] else 0
    ax.annotate(f"sequential -> batched:\n{fold:.1f}x less energy",(2.4,max(y)*0.62),ha="center",fontsize=10.5,color=ACC,fontweight="bold")
c1.set_ylabel("Energy per token  (J / token)",fontsize=11.5); c1.set_ylim(0,max([x["jtok"] for x in ap]+[x["jtok"] for x in nv])*1.3)
lower_note(c1)
save(fig,"11_batching_compare.png")

# ---------- 12 KV cache schematic (own drawing; concept per Kwon et al., SOSP 2023) ----------
# Work per decode step: without a cache every step recomputes K/V for the whole
# prefix, so cost grows with position; with the cache only the new token is computed.
steps=[1,2,3,4,5]
fig,(k1,k2)=plt.subplots(1,2,figsize=(9.6,3.9),sharey=True)
k1.bar(steps,steps,0.62,color=ACC,zorder=3,label="recomputed each step")
for s in steps: k1.annotate(f"{s}",(s,s),textcoords="offset points",xytext=(0,4),ha="center",fontsize=10,color=INK)
k1.text(0.0,1.04,"No KV cache: work grows every step",transform=k1.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
k1.legend(frameon=False,fontsize=9.5,loc="upper left")
k2.bar(steps,[s-1 for s in steps],0.62,color=GREY,zorder=3,label="read from cache (free)")
k2.bar(steps,[1]*len(steps),0.62,bottom=[s-1 for s in steps],color=BLUE,zorder=4,label="newly computed")
for s in steps: k2.annotate("1",(s,s),textcoords="offset points",xytext=(0,4),ha="center",fontsize=10,color=BLUE,fontweight="bold")
k2.text(0.0,1.04,"With KV cache: only the new token",transform=k2.transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
k2.legend(frameon=False,fontsize=9.5,loc="upper left")
for ax in (k1,k2):
    ax.set_xticks(steps); ax.set_xticklabels([f"tok {s}" for s in steps],fontsize=10.5)
    ax.set_xlim(0.4,5.6); ax.set_ylim(0,6.6); ax.set_xlabel("Decode step",fontsize=11); ygrid(ax)
k1.set_ylabel("Attention K/V computed  (tokens)",fontsize=11.5)
save(fig,"12_kv_cache.png")

# ---------- 13 all three metrics across the four configurations, both machines ----------
VK=["single","seqs1","batch_no_cache","batch_cache"]; VL=["single","sequential","batch\nno cache","batch\n+cache"]
apv=[data["apple"]["qwen-0.5b"]["auto"][v] for v in VK]
nvv=[data["nvidia"]["qwen-0.5b"]["900"][v] for v in VK]
fig,axs=plt.subplots(1,3,figsize=(13.6,3.9))
w=0.36; xg=list(range(4))
for ax,(metric,lab,fmt) in zip(axs,[("jtok","Energy per token  (J / token)","{:.3f}"),
                                    ("ttft","Time to first token, TTFT  (ms)","{:.0f}"),
                                    ("tpot","Time per output token, TPOT  (ms)","{:.2f}")]):
    for d,col,name,off in ((apv,BLUE,"Apple M4 Pro",-w/2),(nvv,ACC,"NVIDIA RTX 8000",+w/2)):
        y=[x.get(metric) for x in d]; sd=cis([sd_of(x,f"{metric}_sd") for x in d])
        xs=[g+off for g in xg]
        ax.bar(xs,y,w,yerr=sd,color=col,capsize=3,ecolor=EB,alpha=0.92,label=name,zorder=3,error_kw={"elinewidth":1})
        for x,v,s in zip(xs,y,sd): ax.annotate(fmt.format(v),(x,v+s),textcoords="offset points",xytext=(0,4),ha="center",fontsize=8,color=col)
    ax.set_xticks(xg); ax.set_xticklabels(VL,fontsize=9.5); ax.set_xlim(-0.7,3.7)
    ax.set_ylabel(lab,fontsize=11); ygrid(ax); lower_note(ax)
    top=max([x.get(metric) for x in apv]+[x.get(metric) for x in nvv])
    ax.set_ylim(0,top*1.3)
axs[0].text(0.0,1.11,"Energy: batching wins",transform=axs[0].transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
axs[1].text(0.0,1.11,"TTFT: the cache wins",transform=axs[1].transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
axs[2].text(0.0,1.11,"TPOT: batching wins again",transform=axs[2].transAxes,fontsize=12.5,fontweight="bold",color=INK,va="bottom")
axs[0].legend(frameon=False,fontsize=9.5,loc="upper right")
save(fig,"13_three_metrics.png")

# ---------- 14 memory layout: unified (Apple) vs discrete (NVIDIA) ----------
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
def _box(ax,x,y,w,h,label,sub,fc,tc="white",fs=12,sfs=9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.06",fc=fc,ec="none"))
    ax.text(x+w/2,y+h*0.60,label,ha="center",va="center",color=tc,fontsize=fs,fontweight="bold")
    if sub: ax.text(x+w/2,y+h*0.26,sub,ha="center",va="center",color=tc,fontsize=sfs)

fig,(g1,g2)=plt.subplots(1,2,figsize=(13.2,4.0))
for ax in (g1,g2): ax.set_xlim(0,10); ax.set_ylim(0,7); ax.axis("off")

g1.text(0,6.6,"Apple M4 Pro - unified memory",fontsize=13,fontweight="bold",color=INK)
_box(g1,0.4,4.6,4.2,1.2,"CPU","10P + 4E cores",DGREY)
_box(g1,5.4,4.6,4.2,1.2,"GPU","20 cores",BLUE)
_box(g1,0.4,1.9,9.2,1.5,"Unified memory  -  24 GB @ 273 GB/s","one pool, both processors address it directly",INK)
for x in (2.5,7.5):
    g1.add_patch(FancyArrowPatch((x,4.6),(x,3.42),arrowstyle="-",lw=2.4,color="#8a8a8a"))
g1.text(5.0,1.35,f"no PCIe hop, no separate GDDR  ->  measured idle {median(data['idle']['apple']):.1f} W",ha="center",fontsize=10.5,color=BLUE,fontweight="bold")

g2.text(0,6.6,"NVIDIA RTX 8000 - discrete memory",fontsize=13,fontweight="bold",color=INK)
_box(g2,0.3,4.6,4.2,1.2,"CPU","Xeon Silver 4210R",DGREY)
_box(g2,0.3,2.4,4.2,1.2,"System RAM","32 GB",INK)
_box(g2,5.5,4.6,4.2,1.2,"GPU","RTX 8000",ACC)
_box(g2,5.5,2.4,4.2,1.2,"VRAM (GDDR6)","48 GB @ 672 GB/s",INK)
for x in (2.4,7.6):
    g2.add_patch(FancyArrowPatch((x,4.6),(x,3.62),arrowstyle="-",lw=2.4,color="#8a8a8a"))
g2.add_patch(FancyArrowPatch((4.5,3.0),(5.5,3.0),arrowstyle="<|-|>",mutation_scale=13,lw=2.2,color=ACC))
g2.text(5.0,3.35,"PCIe",ha="center",fontsize=10,color=ACC,fontweight="bold")
g2.text(5.0,1.35,f"discrete board + GDDR + PCIe always powered  ->  measured idle {median(data['idle']['nvidia']['900']):.0f} W at 900 MHz",ha="center",fontsize=10.5,color=ACC,fontweight="bold")
save(fig,"14_memory_layout.png")

# ---------- 15 where each knob acts in the serving pipeline ----------
fig,ax=plt.subplots(figsize=(13.2,4.0))
ax.set_xlim(0,15); ax.set_ylim(0,7); ax.axis("off")
stages=[(0.3,"Requests","arrive from users",GREY,INK),
        (3.3,"Serving system","vLLM scheduler",DGREY,"white"),
        (6.6,"Model","attention + KV cache",BLUE,"white"),
        (9.9,"Hardware","GPU cores + memory",ACC,"white"),
        (13.0,"Tokens","returned",GREY,INK)]
for x,lab,sub,fc,tc in stages:
    w=2.5 if lab not in ("Requests","Tokens") else 1.7
    _box(ax,x,3.9,w,1.4,lab,sub,fc,tc=tc,fs=12,sfs=8.5)
for x0,x1 in ((2.0,3.3),(5.8,6.6),(9.1,9.9),(12.4,13.0)):
    ax.add_patch(FancyArrowPatch((x0,4.6),(x1,4.6),arrowstyle="-|>",mutation_scale=15,lw=2,color="#8a8a8a"))
knobs=[(4.55,"Batching","how many requests\nshare one pass",DGREY),
       (7.85,"KV caching","reuse attention state\ninstead of recomputing",BLUE),
       (11.15,"GPU clock (DVFS)","how fast the silicon\nruns, and at what voltage",ACC)]
for x,lab,sub,col in knobs:
    ax.add_patch(FancyArrowPatch((x,3.9),(x,2.9),arrowstyle="-|>",mutation_scale=13,lw=2,color=col))
    ax.text(x,2.55,lab,ha="center",fontsize=12,fontweight="bold",color=col)
    ax.text(x,1.55,sub,ha="center",fontsize=9.5,color="#444")
ax.text(0.3,6.2,"Each knob acts at a different layer - which is why they move different metrics",fontsize=12.5,fontweight="bold",color=INK)
save(fig,"15_knobs_pipeline.png")

print("charts:", sorted(os.listdir(OUT)))
