"""Plot your actual learning history and optional evaluation results."""
import argparse, json, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--history',default='policy_history.json'); p.add_argument('--log',default='run_results.csv'); p.add_argument('--out',default='results'); a=p.parse_args()
out=Path(a.out); out.mkdir(exist_ok=True,parents=True); h=json.loads(Path(a.history).read_text()); epochs=[r['epoch'] for r in h]
fig,axs=plt.subplots(1,3,figsize=(12,3.6)); axs[0].plot(epochs,[r['train'] for r in h],label='Train'); axs[0].plot(epochs,[r['val'] for r in h],label='Validation'); axs[0].set_yscale('log'); axs[0].set_title('Loss (log scale)'); axs[0].legend(); axs[1].plot(epochs,[100*r['grip_acc'] for r in h]); axs[1].set_title('Gripper accuracy (%)'); axs[1].set_ylim(0,101); axs[2].plot(epochs,[r['img_dep'] for r in h]); axs[2].set_title('Image dependency'); axs[2].set_ylim(bottom=0)
for ax in axs: ax.set_xlabel('Epoch'); ax.grid(alpha=.2)
fig.tight_layout(); fig.savefig(out/'training_curves.png',dpi=160); plt.close(fig)
if Path(a.log).exists():
    rows=list(csv.DictReader(open(a.log))); valid=[r for r in rows if r['result'] in ('success','fail')]; colours=['black','white','blue','orange','yellow']; groups=[[r for r in valid if r.get('colour')==c] for c in colours]; rates=[100*sum(r['result']=='success' for r in g)/len(g) if g else 0 for g in groups]
    fig,ax=plt.subplots(figsize=(6,4)); bars=ax.bar(colours,rates,color=['#333333','#bbbbbb','#3978c8','#ed8b22','#eacb00']); ax.set_ylim(0,110); ax.set_ylabel('Success (%)'); ax.set_title('Completed trials in selected log'); ax.bar_label(bars,labels=[f"{sum(r['result']=='success' for r in g)}/{len(g)}" for g in groups],padding=3); fig.tight_layout(); fig.savefig(out/'success_rates.png',dpi=160); plt.close(fig)
print('Plots saved in',out)
