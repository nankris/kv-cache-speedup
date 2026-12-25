import csv,json,subprocess,sys,itertools,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t
R=Path(__file__).resolve().parent; root=R.parent
v=subprocess.run([sys.executable,str(root/'scripts/validate_gpu.py')],capture_output=True,text=True,check=True)
(R/'validation.txt').write_text(v.stdout)
def pairs(folder):
 rows=list(csv.DictReader((folder/'timings.csv').open())); d={}
 for r in rows:
  key=tuple(int(r[k]) for k in ['prompt_tokens','output_tokens','repeat'])
  p,o,b=key; cache=r['use_cache']=='True'
  ids=json.loads((folder/f'output_p{p}_n{o}_r{b}_c{int(cache)}.json').read_text())
  assert len(ids)==o
  assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()==r['output_sha256']
  assert float(r['seconds'])>0
  d.setdefault(key,{})[r['use_cache']=='True']=r
 return [(key,float(a[False]['seconds'])/float(a[True]['seconds']),a[False]['output_sha256']==a[True]['output_sha256']) for key,a in d.items() if len(a)==2],len(rows)
a,n=pairs(root/'results/gpu/0_6B')
endpoints=[np.exp(np.mean([np.log(r) for (p,o,b),r,_ in a if o==256 and b==rep])) for rep in range(3)]
x=np.log(endpoints); margin=t.ppf(.975,2)*x.std(ddof=1)/np.sqrt(3)
boot=np.exp([np.mean(x[list(ix)]) for ix in itertools.product(range(3),repeat=3)])
b,n_b=pairs(root/'results/gpu_bf16_exploratory/0_6B')
out=dict(fp32_rows=n,repeat_endpoints=endpoints,geomean=float(np.exp(x.mean())),log_t_ci=np.exp([x.mean()-margin,x.mean()+margin]).tolist(),exact_bootstrap_ci=np.quantile(boot,[.025,.975],method='inverted_cdf').tolist(),fp32_cells=[dict(prompt=p,output=o,repeat=b,ratio=r,identical=s) for (p,o,b),r,s in a],bf16_rows=n_b,bf16_pairs=[dict(prompt=p,output=o,repeat=b,ratio=r,identical=s) for (p,o,b),r,s in b])
(R/'audit_summary.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
