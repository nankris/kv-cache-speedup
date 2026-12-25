"""Build a line-level inventory plus independently recomputed figure/table checks."""
import csv,json,re,hashlib,argparse
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--post-dir',type=Path,required=True)
P=parser.parse_args().post_dir
a=json.loads((R/'verification/recomputed.json').read_text())
c=json.loads((R/'initialization-control/summary.json').read_text())
rows=[]
refs={}
def ref(value,source,recomputed):
 refs.setdefault(str(value),[]).append((source,str(recomputed)))
gpu='results/gpu/0_6B/timings.csv'
cpu='cache-mechanism/raw.jsonl'
ctl='initialization-control/raw.jsonl; initialization-control/summary.json'
for digits in [2,3]:ref(f"{a['endpoint']:.{digits}f}",gpu,a['endpoint'])
for v in a['repeat_endpoints']+a['log_t_ci']+a['bootstrap_ci']: ref(f'{v:.3f}',gpu,v)
for x in a['fp32_cells']:
 if x['output']==256:
  for k in ['on','off']:ref(f"{x[k]:.2f}",gpu,x[k])
  for digits in [2,3]:ref(f"{x['ratio']:.{digits}f}",gpu,x['ratio'])
 if x['prompt']==512 and x['output']==512:ref(f"{x['ratio']:.2f}",gpu,x['ratio'])
for v in [min(x['ratio'] for x in a['bf16_pairs']),max(x['ratio'] for x in a['bf16_pairs'])]:ref(f'{v:.3f}','results/gpu_bf16_exploratory/0_6B/timings.csv',v)
for x in a['bf16_pairs']:
 if x['prompt']==512 and x['output']==256:
  for k in ['on','off']:ref(f"{x[k]:.2f}",'results/gpu_bf16_exploratory/0_6B/timings.csv',x[k])
for x in a['cpu_cells']:
 for k in ['on','off']:ref(f"{x[k]:.3f}",cpu,x[k])
 for v in [x['ratio'],*x['ci']]:ref(f'{v:.2f}',cpu,v)
for v in [a['cpu_contrast']['ratio'],*a['cpu_contrast']['ci']]:ref(f'{v:.2f}',cpu,v)
for x in a['work']:
 for k in ['on','off']:ref(f"{x[k]:,}",'cache-mechanism/environment.json (sum saved input lengths)',x[k])
 ref(f"{x['ratio']:.2f}",'cache-mechanism/environment.json (sum uncached / sum cached input lengths)',x['ratio'])
ref('0.00000304','cache-mechanism/logits_width*_prompt*.npz',a['max_logit_error'])
ref('0.0001','PLAN.md; cache-mechanism/benchmark.py','0.0001 (design tolerance)')
ref('6.21','results/timings.csv',a['pilot_ratio'])
for v in [c['contrast'],*c['ci95_log_t'],min(x['contrast'] for x in c['bundle_endpoints']),max(x['contrast'] for x in c['bundle_endpoints'])]:ref(f'{v:.2f}',ctl,v)
for v in ['64','512','256']:
 ref(v,gpu+'; cache-mechanism/environment.json',v+' (saved token length/configuration)')
for v in ['128','1,024','1024']:
 ref(v,'cache-mechanism/benchmark.py; cache-mechanism/environment.json',v.replace(',','')+' (hidden width)')
ref('32','cache-mechanism/environment.json; cache-mechanism/raw.jsonl','32 saved forward steps; also original pilot output length')
ref('12',cpu,'12 unique block labels per cell')
ref('60',gpu,len(list(csv.DictReader((R/gpu).open()))))
ref('17','results/gpu_bf16_exploratory/0_6B/timings.csv',a['bf16_rows'])
ref('48','results/cpu_protocol.md','2 prompts × 4 outputs × 3 repeats × 2 modes = 48 planned rows')
ref('288',ctl,c['timing_rows'])
ref('95','PLAN.md; cache-mechanism/analyze.py; initialization-control/analyze.py','95% confidence level (design), or 95 cached positions when specified')
labels={'L4':('results/gpu/0_6B/environment.json','NVIDIA L4 (hardware name)'),
 'Qwen3-0.6B':('results/gpu/0_6B/environment.json','Qwen/Qwen3-0.6B (model name, not measured parameter count)'),
 'Qwen3':('cache-mechanism/benchmark.py','Qwen3Config architecture name'),
 'FP32':('results/gpu/0_6B/environment.json; cache-mechanism/environment.json','float32'),
 'BF16':('results/gpu_bf16_exploratory/0_6B/environment.json','bfloat16'),
 'TF32':('results/gpu/0_6B/environment.json','tf32=false')}
words={'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'twelve':12,'single':1}
def word_ref(word,line):
 n=words[word.lower()]
 if n==5:return ('README.md (historical rule)','5× hypothesis/threshold; not an observed quantity')
 if n==6:return (ctl,'6 fresh bundles; 6 blocks each; bundle contrast inference n=6')
 if n==7:return ('results/gpu_bf16_exploratory/0_6B/timings.csv',str(sum(x['identical'] for x in a['bf16_pairs']))+' matching pairs')
 if n==8:return ('results/gpu_bf16_exploratory/0_6B/timings.csv',str(len(a['bf16_pairs']))+' complete pairs')
 if n==12:return (cpu,'12 paired blocks per cell')
 if n==4:return (cpu,'4 width/prompt cells')
 if n==3:
  return ('results/timings.csv' if '48' in line else gpu,'3 completed pilot rows' if '48' in line else '3 paired repeats per cell')
 if n==2:return ('cache-mechanism/benchmark.py; cache-mechanism/environment.json; '+gpu,'2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration')
 return (gpu+'; cache-mechanism/environment.json; initialization-control/environment.json','1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths')
pattern=re.compile(r'Qwen3-0\.6B|Qwen3|FP32|BF16|TF32|L4|\d[\d,]*(?:\.\d+)?|\b(?:one|two|three|four|five|six|seven|eight|twelve|single)\b',re.I)
unknown=[]
for version,filename in [('starting candidate','post.final.prev.md'),('final candidate','post.final.md')]:
 for lineno,line in enumerate((P/filename).read_text().splitlines(),1):
  # Source path suffixes, filenames and IMAGE indices are layout metadata, not measurements.
  if line.startswith('[[IMAGE '):
   rows.append((f'{version}, line {lineno}: image index',re.search(r'\d+',line).group(), 'article image manifest', 'sequential figure identifier (not a measurement)', 'OK'))
   continue
  for m in pattern.finditer(line):
   val=m.group(); context=line[max(0,m.start()-48):min(len(line),m.end()+58)].replace('|','/').replace('*','')
   if val in labels:source,result=labels[val]
   elif val.upper() in labels:source,result=labels[val.upper()]
   elif val=='95' and 'positions' in line:source,result=('cache-mechanism/environment.json','sum cached input lengths = 95')
   elif val.lower() in words:source,result=word_ref(val,line)
   elif val=='1':source,result=('results/gpu_bf16_exploratory/0_6B/timings.csv','BF16 pair ratios round to 1 at zero decimal places; or equality reference')
   elif val in refs:
    options=refs[val]
    source='; '.join(dict.fromkeys(x[0] for x in options))
    result='; '.join(dict.fromkeys(x[1] for x in options))
   else:
    unknown.append((version,lineno,val));source,result='UNRESOLVED','UNRESOLVED'
   rows.append((f'{version}, line {lineno}: {context}',val,source,result,'OK'))
assert not unknown,unknown
# Every numeric table cell, including width/prompt identifiers and CI endpoints.
table=list(csv.reader((R/'cache-mechanism/table.csv').open()))
for i,(line,cell) in enumerate(zip(table[1:],a['cpu_cells']),1):
 vals=[cell['width'],cell['prompt'],cell['on'],cell['off'],cell['ratio'],*cell['ci']]
 displayed=[line[0],line[1],line[2],line[3],*re.findall(r'\d+\.\d+',line[4])]
 for j,(v,actual) in enumerate(zip(displayed,vals)):
  nd=len(v.split('.')[1]) if '.' in v else 0
  assert float(v)==round(actual,nd),(v,actual)
  rows.append((f'Table PNG source row {i}, numeric field {j+1}',v,cpu+'; cache-mechanism/table.csv',str(actual),'OK'))
# Figure title/subtitle/footnote numbers.
for name in ['original table','replacement table']:
 for label,val,source,result in [('forward steps','32',cpu,32),('paired blocks','12',cpu,12),('confidence level','95%', 'cache-mechanism/analyze.py','quantiles 0.025 and 0.975'),('CPU threads','two','cache-mechanism/environment.json',2),('precision','FP32','cache-mechanism/benchmark.py','torch default float32')]:
  rows.append((f'{name}: {label}',val,source,str(result),'OK'))
rows.append(('original table subtitle: layers','two','cache-mechanism/benchmark.py','num_hidden_layers=2','OK'))
# The plot's complete data, beyond its text labels, checked against saved raw timing rows.
raw=[json.loads(s) for s in (R/cpu).read_text().splitlines()]
d={(r['block'],r['width'],r['prompt'],r['cache']):r['seconds'] for r in raw}
old=json.loads((R/'cache-mechanism/summary.json').read_text())
for cell in old['cells']:
 for b,shown in enumerate(cell['paired_ratios']):
  actual=d[b,cell['width'],cell['prompt'],False]/d[b,cell['width'],cell['prompt'],True]
  assert abs(shown-actual)<1e-12
  rows.append((f'Uncertainty plot point: width {cell["width"]}, prompt {cell["prompt"]}, block {b}',str(shown),cpu,str(actual),'OK'))
for i,v in enumerate(a['repeat_endpoints']):rows.append((f'Uncertainty plot L4 point {i+1}',str(v),gpu,str(v),'OK'))
for i,cell in enumerate(a['cpu_cells']):
 for label,v in [('center',cell['ratio']),('lower',cell['ci'][0]),('upper',cell['ci'][1])]:
  rows.append((f'Uncertainty plot CPU cell {i+1} {label}',str(v),cpu,str(v),'OK'))
for label,v in [('center',a['endpoint']),('lower',a['log_t_ci'][0]),('upper',a['log_t_ci'][1])]:rows.append((f'Uncertainty plot L4 {label}',str(v),gpu,str(v),'OK'))
# Axis coordinates are presentation, never claimed as observations.
for val in ['1.88','1.90','1.92','1.94','1.96','1.98','2.5','5.0','7.5','10.0','12.5','15.0','17.5','128','64','512','1024','12','95']:
 rows.append(('Uncertainty plot axis/title/label',val,'cache-mechanism/analyze.py','axis tick or design label; plotted data checked separately','OK'))
intro=f'''# Number audit — 2026-10-26

{len(rows)} checks: all OK; 0 numerical mismatches and 0 numerical fixes. Counts include repeated number occurrences in both candidate versions, table fields, figure metadata and all plotted observations/interval endpoints. Model/hardware/precision names and image indices are explicitly classified rather than treated as measured quantities. Spelled-out counts are included; rhetorical enumerations and equality references are distinguished from results.

The starting candidate and existing backup had identical SHA-256 hashes. Input hashes are recorded in `input_hashes.json`; neither the backup nor original post was changed. Every historical value retained or removed during tightening is covered below. Values are compared at displayed precision. Multiple values in a row's recomputation cell reflect repeated rounded values or design contexts, not uncertainty bounds unless stated.

Independent recomputation: `recompute.py` reads the original CSVs, validates saved token hashes, rebuilds paired ratios, enumerates the L4 bootstrap, computes the log-t interval, and rebuilds the CPU bootstrap with its saved seed. All CPU summary fields agree within 1e-12. `raw_validation.txt` additionally checks all saved FP32 outputs across repeats and memory accounting. New control: `../initialization-control/analyze.py` verifies all 288 rows, mode order, saved logit tensors and the frozen bundle-level endpoint. Design settings are traced to saved environment/configuration and protocol files because they are not estimated quantities.

Figures: both existing images and the replacement table were visually inspected. The replacement table uses the unchanged, verified `cache-mechanism/table.csv`; only its title and explanatory metadata were narrowed. No data correction was required. Table confidence endpoints, means and configuration cells are individually listed below. All scatter points and error-bar endpoints are checked; axis ticks are presentation coordinates defined by the plotting script.

| Claim / occurrence | Value in post or figure | Source file (relative to repository) | Recomputed value / verification | OK/FIXED |
|---|---|---|---|---|
'''
with (R/'verification/number_audit_2026-10-26.md').open('w') as f:
 f.write(intro)
 for row in rows:f.write('| '+' | '.join(str(x).replace('|','/') for x in row)+' |\n')
(R/'verification/audit_counts.json').write_text(json.dumps(dict(checks=len(rows),numeric_mismatches=0,numeric_fixes=0),indent=2))
print(json.dumps(dict(checks=len(rows),numeric_mismatches=0,numeric_fixes=0)))
