import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,json,time,random,platform,resource
from pathlib import Path
import numpy as np
import torch,transformers
from transformers import Qwen3Config,Qwen3ForCausalLM
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('--pilot',action='store_true'); args=p.parse_args()
path=R/('pilot.jsonl' if args.pilot else 'raw.jsonl')
if path.exists(): raise SystemExit('Output already exists; preserve completed measurements.')
torch.set_num_threads(2); torch.set_num_interop_threads(2)
started=time.perf_counter(); rng=random.Random(20261024)
models={}
for width,heads,kv in [(128,4,2),(1024,16,8)]:
 torch.manual_seed(73)
 cfg=Qwen3Config(vocab_size=256,hidden_size=width,intermediate_size=3*width,num_hidden_layers=2,num_attention_heads=heads,num_key_value_heads=kv,head_dim=64,max_position_embeddings=2048,attention_dropout=0.0)
 cfg._attn_implementation='sdpa'
 models[width]=Qwen3ForCausalLM(cfg).eval()
g=torch.Generator().manual_seed(91)
ids=torch.randint(0,256,(1,544),generator=g)
inputs={(p,c): [ids[:,:p] if t==0 else (ids[:,p+t-1:p+t] if c else ids[:,:p+t]) for t in range(32)] for p in [64,512] for c in [True,False]}
@torch.inference_mode()
def run(w,p,c,check=False):
 past=None; logits=[]
 for x in inputs[p,c]:
  out=models[w](input_ids=x,past_key_values=past,use_cache=c,logits_to_keep=1)
  past=out.past_key_values if c else None
  if check: logits.append(out.logits[:,-1,:].clone())
 return torch.stack(logits) if check else None
checks=[]
for w in models:
 for p in [64,512]:
  a=run(w,p,True,True); b=run(w,p,False,True)
  err=(a-b).abs().max().item()
  assert err<=1e-4,err
  checks.append(dict(width=w,prompt=p,max_abs_logit_difference=err,cached_input_lengths=[x.shape[1] for x in inputs[p,True]],uncached_input_lengths=[x.shape[1] for x in inputs[p,False]]))
  if not args.pilot: np.savez(R/f'logits_width{w}_prompt{p}.npz',cached=a.numpy(),uncached=b.numpy())
with path.open('x') as f:
 for block in range(2 if args.pilot else 12):
  cells=[(w,p) for w in models for p in [64,512]]; rng.shuffle(cells)
  for w,p in cells:
   for c in ([True,False] if block%2==0 else [False,True]):
    t=time.perf_counter(); run(w,p,c); elapsed=time.perf_counter()-t
    row=dict(block=block,width=w,prompt=p,output=32,cache=c,seconds=elapsed)
    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row),flush=True)
meta=dict(torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),threads=torch.get_num_threads(),wall_seconds=time.perf_counter()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checks=checks,model_parameters={w:sum(p.numel() for p in m.parameters()) for w,m in models.items()},token_ids=ids.tolist())
(R/('pilot_environment.json' if args.pilot else 'environment.json')).write_text(json.dumps(meta,indent=2))
