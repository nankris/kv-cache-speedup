"""Independently recompute article quantities without changing historical results."""
import csv, json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t
R=Path(__file__).resolve().parents[1]
def pairs(folder):
 rows=list(csv.DictReader((R/folder/'timings.csv').open())); lookup={}
 for r in rows:
  p,o,b=(int(r[k]) for k in ['prompt_tokens','output_tokens','repeat']); c=r['use_cache']=='True'
  assert (p,o,b,c) not in lookup
  ids=json.loads((R/folder/f'output_p{p}_n{o}_r{b}_c{int(c)}.json').read_text())
  assert len(ids)==o and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==r['output_sha256']
  lookup[p,o,b,c]=r
 return rows,lookup
a,d=pairs(Path('results/gpu/0_6B')); b,e=pairs(Path('results/gpu_bf16_exploratory/0_6B'))
ratio=lambda d,p,o,b:float(d[p,o,b,False]['seconds'])/float(d[p,o,b,True]['seconds'])
end=np.array([np.exp(np.mean([np.log(ratio(d,p,256,b)) for p in [64,512]])) for b in range(3)])
x=np.log(end); margin=t.ppf(.975,2)*x.std(ddof=1)/np.sqrt(3)
boot=np.exp([x[list(ix)].mean() for ix in itertools.product(range(3),repeat=3)])
fp=[]
for p in [64,512]:
 for o in [32,64,128,256,512]:
  rs=[ratio(d,p,o,b) for b in range(3)]
  assert len({d[p,o,b,c]['output_sha256'] for b in range(3) for c in [True,False]})==1
  fp.append(dict(prompt=p,output=o,on=np.mean([float(d[p,o,b,True]['seconds']) for b in range(3)]),off=np.mean([float(d[p,o,b,False]['seconds']) for b in range(3)]),ratio=float(np.exp(np.log(rs).mean()))))
bf=[]
for p,o,b,c in e:
 if c and (p,o,b,False) in e:
  bf.append(dict(prompt=p,output=o,ratio=ratio(e,p,o,b),on=float(e[p,o,b,True]['seconds']),off=float(e[p,o,b,False]['seconds']),identical=e[p,o,b,True]['output_sha256']==e[p,o,b,False]['output_sha256']))
raw=[json.loads(s) for s in (R/'cache-mechanism/raw.jsonl').read_text().splitlines()]
look={(r['block'],r['width'],r['prompt'],r['cache']):r['seconds'] for r in raw}
assert len(raw)==len(look)==96
ix=np.random.default_rng(20261024).integers(0,12,(20000,12))
def stats(a):
 x=np.log(a)
 return dict(ratio=float(np.exp(x.mean())),ci=np.quantile(np.exp(x[ix].mean(axis=1)),[.025,.975]).tolist())
cells=[]; ratios={}; errs=[]
for w in [128,1024]:
 for p in [64,512]:
  z=np.load(R/f'cache-mechanism/logits_width{w}_prompt{p}.npz')
  errs.append(float(np.max(np.abs(z['cached']-z['uncached']))))
  ratios[w,p]=np.array([look[i,w,p,False]/look[i,w,p,True] for i in range(12)])
  cells.append(dict(width=w,prompt=p,n=12,on=np.mean([look[i,w,p,True] for i in range(12)]),off=np.mean([look[i,w,p,False] for i in range(12)]),**stats(ratios[w,p])))
contrast=stats(np.sqrt(ratios[1024,64]/ratios[128,64]*ratios[1024,512]/ratios[128,512]))
old=json.loads((R/'cache-mechanism/summary.json').read_text())
for a,b in zip(cells,old['cells']):
 assert np.allclose([a['on'],a['off'],a['ratio'],*a['ci']],[b['cache_seconds'],b['no_cache_seconds'],b['ratio'],*b['ci']],rtol=0,atol=1e-12)
assert np.allclose([contrast['ratio'],*contrast['ci']],[old['width_interaction']['ratio'],*old['width_interaction']['ci']],rtol=0,atol=1e-12)
pilot=list(csv.DictReader((R/'results/timings.csv').open()))
out=dict(fp32_rows=len(d),endpoint=float(np.exp(x.mean())),repeat_endpoints=end.tolist(),log_t_ci=np.exp([x.mean()-margin,x.mean()+margin]).tolist(),bootstrap_ci=np.quantile(boot,[.025,.975],method='inverted_cdf').tolist(),fp32_cells=fp,bf16_rows=len(e),bf16_pairs=bf,cpu_cells=cells,cpu_contrast=contrast,max_logit_error=max(errs),pilot_rows=len(pilot),pilot_ratio=float(pilot[1]['seconds'])/float(pilot[0]['seconds']),work=[dict(prompt=p,on=p+31,off=sum(range(p,p+32)),ratio=sum(range(p,p+32))/(p+31)) for p in [64,512]])
(R/'verification/recomputed.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
