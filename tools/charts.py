# Plain matplotlib charts for the poster (default colour cycle, boxed axes, error bars = std over seeds)
import csv, os, statistics as st
HERE=os.path.dirname(os.path.abspath(__file__))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R={(r['run'],r['eval']):float(r['success']) for r in csv.DictReader(open(os.path.join(HERE,'..','results','results.csv')))}
def a(runs,ev='TE'):
    v=[R[(x,ev)] for x in runs if (x,ev) in R]; return (st.mean(v), st.stdev(v) if len(v)>1 else 0, len(v))
plt.rcParams.update({"font.size":14,"axes.titlesize":14,"legend.fontsize":13,"xtick.labelsize":13.5,"ytick.labelsize":12,"axes.labelsize":13,"xtick.direction":"in","ytick.direction":"in",
                     "font.family":"DejaVu Sans","savefig.dpi":220,"savefig.bbox":"tight","savefig.transparent":True,"legend.framealpha":0.9})
C0,C1,C2,C3,C7='C0','C1','C2','C3','C7'
B=[f'cube_scripted_baseline_seed{s}' for s in range(3)]
def ax_pct(ax,top=105):
    ax.set_ylim(0,top); ax.set_ylabel("Success rate (%)"); ax.yaxis.grid(True,alpha=0.3)
def bars(ax,groups,series,width=0.8):
    n=len(series); w=width/n
    for j,(name,color,vals) in enumerate(series):
        xs=[i+(j-(n-1)/2)*w for i in range(len(groups))]
        ax.bar(xs,[v[0] for v in vals],w*0.9,yerr=[v[1] if v[1]>0 else float("nan") for v in vals],capsize=3,color=color,label=name,error_kw=dict(lw=1))
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
# 1 chunk size
ks=[1,10,50,100,200,400]
def runs(k): return B if k==100 else [f"cube_scripted_k{k}_seed{s}" for s in range(3)]
norm=[a(runs(k)) for k in ks]; mov=[a([x+"_perturb40" for x in runs(k)]) for k in ks[1:]]
fig,ax=plt.subplots(figsize=(5.0,2.55))
ax.errorbar(range(6),[m[0] for m in norm],yerr=[m[1] for m in norm],fmt='-o',color=C0,capsize=3,label="normal test")
ax.errorbar(range(1,6),[m[0] for m in mov],yerr=[m[1] for m in mov],fmt='--s',color=C3,capsize=3,label="cube moved at t = 40")
ax.axvline(3,color="k",lw=0.8,ls=":"); ax.text(3.08,98,"default",style="italic",fontsize=13)
ax.set_xticks(range(6)); ax.set_xticklabels(ks); ax.set_xlabel("chunk size k"); ax_pct(ax,108); ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,frameon=False,columnspacing=1,handlelength=1.6)
fig.savefig(HERE+"/../poster/figures/tex_chunk.png"); plt.close(fig)
# 2 reset (teammate, held-out protocol: 3 seeds x 50 episodes, pose seed 3000)
def vlab(ax,x,y,txt,fs=12): ax.text(x,y+2,txt,ha="center",va="bottom",fontsize=fs,fontweight="bold")
fig,ax=plt.subplots(figsize=(5.6,2.85))
xs=[0,1.4,2.4,3.4,4.4]; vals=[86.0,36.7,52.0,82.0,84.0]; cols=[C7,C3,C1,C2,'#98df8a']
labs=["no move","original","newer\nfirst","auto\nreset","known\ntime"]
ax.bar(xs,vals,0.75,color=cols)
for x,v in zip(xs,vals): vlab(ax,x,v,f"{v:.0f}%")
ax.axvline(0.7,color='k',lw=0.8,ls=':')
ax.text(2.9,110,"cube moved at t = 40",ha="center",style="italic",fontsize=14)
ax.set_xticks(xs); ax.set_xticklabels(labs); ax_pct(ax,122); ax.set_yticks([0,25,50,75,100])
fig.savefig(HERE+"/../poster/figures/tex_reset.png"); plt.close(fig)
# 3 recovery
fig,ax=plt.subplots(figsize=(5.6,3.6)); w=0.2
ser=[("ACT, 50 demos",C0,[a(B),a([b+'_perturb40' for b in B])]),
 ("+ recovery demos",C3,[a([f'recovery100_seed{s}' for s in range(2)]),a([f'recovery100_seed{s}_perturb40_v2' for s in range(2)])]),
 ("+ masked loss",C2,[a([f'recovery100_masked_seed{s}' for s in range(2)]),a([f'recovery100_masked_seed{s}_perturb40_v2' for s in range(2)])]),
 ("ACT, 100 plain demos",C7,[a(['cube_n100_seed0']),a(['cube_n100_seed0_perturb40'])])]
for j,(n,c,vals) in enumerate(ser):
    for i,m in enumerate(vals):
        x=i+(j-1.5)*w; ax.bar(x,m[0],w*0.92,color=c,label=n if i==0 else None,yerr=m[1] if m[1]>0 else None,capsize=3,error_kw=dict(lw=1))
        vlab(ax,x,m[0]+(m[1] if m[1]>0 else 0),f"{m[0]:.0f}",11)
ax.set_xticks([0,1]); ax.set_xticklabels(["normal test","cube moved at t = 40"]); ax_pct(ax,118); ax.set_yticks([0,25,50,75,100])
ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,columnspacing=0.8,handlelength=1.2,frameon=False)
fig.savefig(HERE+"/../poster/figures/tex_recovery.png"); plt.close(fig)
# 4 camera dropout
CD=[f'cube_camdrop30_seed{s}' for s in range(3)]
conds=[("normal",""),("blackout","_blackout"),("no joints","_noqpos")]
fig,ax=plt.subplots(figsize=(5.0,2.3))
bars(ax,[c[0] for c in conds],[("ACT",C0,[a([x+s for x in B]) for _,s in conds]),("dropout 30%",C1,[a([x+s for x in CD]) for _,s in conds])],0.7)
ax.text(2.175,1.5,"0",ha="center")
ax_pct(ax,108); ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,frameon=False)
fig.savefig(HERE+"/../poster/figures/tex_camdrop.png"); plt.close(fig)
# 5 corruptions
conds=[("clean",""),("darker",'_dark'),("tint",'_tint'),("shift",'_shift'),("noise",'_noise')]
fig,ax=plt.subplots(figsize=(5.0,2.3))
bars(ax,[c[0] for c in conds],[("ACT",C0,[a([r+s for r in B]) for _,s in conds]),
 ("shift+colour aug.",C1,[a([f'cube_aug_both_seed{i}{s}' for i in range(3)]) for _,s in conds]),
 ("+ noise aug.",C2,[a(['cube_aug_all_seed0'+s]) for _,s in conds])])
ax_pct(ax,108); ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=3,columnspacing=0.8,handlelength=1.2,frameon=False)
fig.savefig(HERE+"/../poster/figures/tex_corrupt.png"); plt.close(fig)
# 6 colour (random-colour runs: 2 seeds; cube_randcolor_seed{0,1}[_cube*] result_TE.txt on the cluster, not in results.csv)
RC={'':(97,1.4,2),'_cubegreen':(98,0,2),'_cubeyellow':(100,0,2),'_cubeblue':(90,2.8,2),'_cubegray':(87,1.4,2)}
cols=[('red*',''),('green','_cubegreen'),('yellow','_cubeyellow'),('blue','_cubeblue'),('gray','_cubegray')]
fig,ax=plt.subplots(figsize=(5.0,2.3))
bars(ax,[c[0] for c in cols],[("ACT",C0,[a([r+s for r in B]) for _,s in cols]),
 ("colour jitter",C1,[a(['cube_aug_color_seed0'+s]) for _,s in cols]),
 ("random colours",C2,[RC[s] for _,s in cols])],0.75)
ax_pct(ax,108); ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=3,columnspacing=0.8,handlelength=1.2,frameon=False)
fig.savefig(HERE+"/../poster/figures/tex_colour.png"); plt.close(fig)
print("ok")
