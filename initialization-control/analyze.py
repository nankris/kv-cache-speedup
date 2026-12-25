"""Score the frozen bundle-level contrast and validate raw observations."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
R=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (R/'raw.jsonl').read_text().splitlines()]
d={(r['bundle'],r['block'],r['width'],r['prompt'],r['cache']):r['seconds'] for r in rows}
assert len(rows)==len(d)==288 and all(v>0 for v in d.values())
endpoints=[]; per_bundle=[]; errors=[]
for s in range(6):
 logs=[]
 for w in [128,1024]:
  for p in [64,512]:
   z=np.load(R/f'logits_bundle{s}_width{w}_prompt{p}.npz')
   assert z['cached'].shape==z['uncached'].shape==(32,1,256)
   errors.append(float(np.max(np.abs(z['cached']-z['uncached']))))
   for b in range(6):
    order=[r['cache'] for r in rows if (r['bundle'],r['block'],r['width'],r['prompt'])==(s,b,w,p)]
    assert order==([True,False] if b%2==0 else [False,True])
 for b in range(6):
  for p in [64,512]:
   logs.append(np.log(d[s,b,1024,p,False]/d[s,b,1024,p,True])-np.log(d[s,b,128,p,False]/d[s,b,128,p,True]))
 endpoint=float(np.exp(np.mean(logs)))
 endpoints.append(endpoint)
 per_bundle.append(dict(bundle=s,weight_seed=101+s,token_seed=201+s,contrast=endpoint))
x=np.log(endpoints); margin=t.ppf(.975,5)*x.std(ddof=1)/np.sqrt(6)
ci=np.exp([x.mean()-margin,x.mean()+margin]).tolist()
valid=max(errors)<=.0001
summary=dict(n_bundles=6,blocks_per_bundle=6,timing_rows=len(rows),bundle_endpoints=per_bundle,
 contrast=float(np.exp(x.mean())),ci95_log_t=ci,max_abs_logit_difference=max(errors),numerical_valid=valid,
 decision='direction replicated' if valid and min(endpoints)>1 and ci[0]>1 else ('unconfirmed' if valid else 'invalid'),
 limitations='Same CPU session; untrained architectures; weights and token sequence vary together; approximate log-t assumptions with six bundles.')
(R/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
