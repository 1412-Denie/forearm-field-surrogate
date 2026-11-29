import csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def load(p, n=25):
    r=list(csv.DictReader(open(p)))[:n]
    return r
S={"Optuna TPE":load("../hpo/trials.csv"),"Random search":load("trials_random.csv"),"Grid search (lr x wd)":load("trials_grid.csv")}
col={"Optuna TPE":"#1f77b4","Random search":"#ff7f0e","Grid search (lr x wd)":"#2ca02c"}
fig,ax=plt.subplots(figsize=(6.5,4))
rows=[]
for k,r in S.items():
    e=np.array([float(x["val_mean_rel_l2"])*100 for x in r])
    ax.plot(range(1,len(e)+1),np.minimum.accumulate(e),drawstyle="steps-post",lw=2,label=k,color=col[k])
    ax.scatter(range(1,len(e)+1),e,s=10,alpha=.35,color=col[k])
    b=r[int(e.argmin())]
    rows.append((k,len(e),e.min(),int(e.argmin())+1,b))
ax.set_ylim(0.4,1.6); ax.set_xlabel("Trial number"); ax.set_ylabel("Validation error (%)")
ax.set_title("Best validation error found so far (25 trials each, one run per trial)",fontsize=9)
ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig("hpo_comparison.png",dpi=200)
with open("hpo_comparison_table.md","w") as f:
    f.write("| Method | Trials | Best val. error (%) | Found at trial | Width | Layers | PCA k | Act. | lr | wd | Batch |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for k,n,m,i,b in rows:
        f.write(f"| {k} | {n} | {m:.3f} | {i} | {b['width']} | {b['depth']} | {b['k']} | {b['act']} | {float(b['lr']):.4f} | {float(b['wd']):.3f} | {b['batch']} |\n")
print(open("hpo_comparison_table.md").read())
