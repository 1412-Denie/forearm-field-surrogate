import csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows=[]
for src,name in (("../hpo/trials.csv","TPE"),("trials_random.csv","Random"),("trials_grid.csv","Grid")):
    for r in csv.DictReader(open(src)): r["m"]=name; rows.append(r)
def feat(r):
    return [np.log10(float(r["width"])),float(r["depth"]),np.log2(float(r["k"])),1.0 if r["act"]=="gelu" else 0.0,
            np.log10(float(r["lr"])),np.log10(float(r["wd"])),np.log2(float(r["batch"]))]
X=np.array([feat(r) for r in rows]); e=np.array([float(r["val_mean_rel_l2"])*100 for r in rows])
Z=(X-X.mean(0))/(X.std(0)+1e-9); U,S,Vt=np.linalg.svd(Z,full_matrices=False); P=U[:,:2]*S[:2]
ev=S**2/np.sum(S**2)
fig,ax=plt.subplots(figsize=(6.5,4.5))
sc=ax.scatter(P[:,0],P[:,1],c=np.clip(e,0.5,2.0),cmap="viridis_r",s=40,edgecolor="k",linewidth=.3)
mk={"TPE":"o","Random":"s","Grid":"^"}
for m,mm in mk.items():
    idx=[i for i,r in enumerate(rows) if r["m"]==m]
    ax.scatter(P[idx,0],P[idx,1],marker=mm,facecolors="none",edgecolors="k",s=60,linewidth=.4,label=m)
b=e.argmin(); ax.scatter(P[b,0],P[b,1],marker="*",s=250,color="red",zorder=5,label=f"best {e[b]:.2f} %")
ax.set_xlabel(f"PC 1 of the settings ({ev[0]*100:.0f} %)"); ax.set_ylabel(f"PC 2 of the settings ({ev[1]*100:.0f} %)")
ax.set_title("All trials in a 2-D view of the search space (colour = validation error)",fontsize=9)
plt.colorbar(sc,label="Validation error (%), clipped at 0.5 to 2.0"); ax.legend(fontsize=7); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("hpo_pca_trials.png",dpi=200); print(len(rows),ev[:2])
