import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (R/'raw.jsonl').read_text().splitlines()]
assert len(rows)==96
lookup={(r['block'],r['width'],r['prompt'],r['cache']):r['seconds'] for r in rows}
assert len(lookup)==96
for w in [128,1024]:
 for p in [64,512]:
  for b in range(12):
   modes=[r['cache'] for r in rows if (r['width'],r['prompt'],r['block'])==(w,p,b)]
   assert modes==([True,False] if b%2==0 else [False,True])
  logits=np.load(R/f'logits_width{w}_prompt{p}.npz')
  assert logits['cached'].shape==(32,1,256)
  assert np.max(np.abs(logits['cached']-logits['uncached']))<=1e-4
assert all(r['seconds']>0 for r in rows)
rng=np.random.default_rng(20261024); ix=rng.integers(0,12,(20000,12))
def stats(a):
 x=np.log(a); boot=np.exp(x[ix].mean(axis=1))
 return dict(ratio=float(np.exp(x.mean())),ci=np.quantile(boot,[.025,.975]).tolist(),paired_ratios=list(a))
cells=[]; ratios={}
for w in [128,1024]:
 for p in [64,512]:
  a=np.array([lookup[b,w,p,False]/lookup[b,w,p,True] for b in range(12)])
  ratios[w,p]=a
  cells.append(dict(width=w,prompt=p,n=12,cache_seconds=np.mean([lookup[b,w,p,True] for b in range(12)]),no_cache_seconds=np.mean([lookup[b,w,p,False] for b in range(12)]),**stats(a)))
interaction=stats(np.sqrt((ratios[1024,64]/ratios[128,64])*(ratios[1024,512]/ratios[128,512])))
meta=json.loads((R/'environment.json').read_text())
work=[dict(prompt=p,cached_positions=p+31,uncached_positions=sum(p+t for t in range(32)),position_ratio=sum(p+t for t in range(32))/(p+31)) for p in [64,512]]
summary=dict(cells=cells,width_interaction=interaction,work=work,max_logit_error=max(c['max_abs_logit_difference'] for c in meta['checks']),wall_seconds=meta['wall_seconds'],max_rss_kib=meta['max_rss_kib'])
(R/'summary.json').write_text(json.dumps(summary,indent=2))
with (R/'table.csv').open('w') as f:
 wr=csv.writer(f); wr.writerow(['Width','Prompt tokens','Cache on (s)','Cache off (s)','Off/on [95% CI]'])
 for c in cells: wr.writerow([c['width'],c['prompt'],f"{c['cache_seconds']:.3f}",f"{c['no_cache_seconds']:.3f}",f"{c['ratio']:.2f} [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]"])
audit=json.loads((R/'audit_summary.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for i,c in enumerate(cells):
 axs[1].scatter(np.full(12,i),c['paired_ratios'],s=16,alpha=.6,color='#187c91')
 axs[1].errorbar(i,c['ratio'],yerr=[[c['ratio']-c['ci'][0]],[c['ci'][1]-c['ratio']]],fmt='D',color='black',capsize=5)
axs[1].set_xticks(range(4),['128 / 64','128 / 512','1024 / 64','1024 / 512']); axs[1].set_xlabel('Width / prompt tokens'); axs[1].set_title('CPU mechanism probe: 12 paired blocks')
axs[0].scatter([0]*3,audit['repeat_endpoints'],s=40,color='#187c91')
v=audit['geomean']; lo,hi=audit['log_t_ci']
axs[0].errorbar(.2,v,yerr=[[v-lo],[hi-v]],fmt='D',color='black',capsize=5)
axs[0].set_xlim(-.4,.6); axs[0].set_xticks([0,.2],['Three\nrepeats','95% log-t\ninterval']); axs[0].set_title('Original L4 FP32 endpoint'); axs[0].set_ylim(1.88,1.98)
for ax in axs: ax.set_ylabel('No-cache time / cache time'); ax.grid(axis='y',alpha=.2)
fig.savefig(R/'uncertainty.png',dpi=160); plt.close(fig)
print(json.dumps(summary,indent=2))
