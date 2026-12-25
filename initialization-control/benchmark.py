"""Initialization and fixed-continuation sensitivity with immutable raw outputs."""
import os
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import json, random, time, resource, platform, hashlib
from pathlib import Path
import numpy as np
import torch, transformers
from transformers import Qwen3Config, Qwen3ForCausalLM
R = Path(__file__).resolve().parent
if (R/'raw.jsonl').exists():
    raise SystemExit('Raw output exists; refusing to overwrite.')
torch.set_num_threads(2)
torch.set_num_interop_threads(2)
started = time.perf_counter()
cpu_started = time.process_time()
rng = random.Random(20261026)
bundles = list(range(6))
rng.shuffle(bundles)
checks = []
configs = {}
@torch.inference_mode()
def run(model, inputs, cache, check=False):
    past = None
    logits = []
    for x in inputs:
        out = model(input_ids=x, past_key_values=past, use_cache=cache, logits_to_keep=1)
        past = out.past_key_values if cache else None
        if check:
            logits.append(out.logits[:, -1, :].clone())
    return torch.stack(logits) if check else None
with (R/'raw.jsonl').open('x') as f:
    for bundle in bundles:
        models = {}
        for width, heads, kv in [(128,4,2), (1024,16,8)]:
            torch.manual_seed(101+bundle)
            cfg = Qwen3Config(vocab_size=256, hidden_size=width, intermediate_size=3*width,
                num_hidden_layers=2, num_attention_heads=heads, num_key_value_heads=kv,
                head_dim=64, max_position_embeddings=2048, attention_dropout=0.0)
            cfg._attn_implementation = 'sdpa'
            models[width] = Qwen3ForCausalLM(cfg).eval()
            configs[width] = cfg.to_dict()
        ids = torch.randint(0,256,(1,544),generator=torch.Generator().manual_seed(201+bundle))
        (R/f'tokens_bundle{bundle}.json').write_text(json.dumps(ids.tolist()))
        inputs = {(p,c): [ids[:,:p] if t==0 else (ids[:,p+t-1:p+t] if c else ids[:,:p+t])
                         for t in range(32)] for p in [64,512] for c in [True,False]}
        for w in models:
            for p in [64,512]:
                a = run(models[w],inputs[p,True],True,True)
                b = run(models[w],inputs[p,False],False,True)
                error = (a-b).abs().max().item()
                checks.append(dict(bundle=bundle,width=w,prompt=p,max_abs_logit_difference=error))
                np.savez(R/f'logits_bundle{bundle}_width{w}_prompt{p}.npz',cached=a.numpy(),uncached=b.numpy())
        for block in range(6):
            cells = [(w,p) for w in models for p in [64,512]]
            rng.shuffle(cells)
            for w,p in cells:
                for cache in ([True,False] if block%2==0 else [False,True]):
                    tick = time.perf_counter()
                    run(models[w],inputs[p,cache],cache)
                    row = dict(bundle=bundle,weight_seed=101+bundle,token_seed=201+bundle,
                               block=block,width=w,prompt=p,output=32,cache=cache,seconds=time.perf_counter()-tick)
                    f.write(json.dumps(row)+'\n')
                    f.flush()
        print(f'Completed bundle {bundle}',flush=True)
meta = dict(torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,
            python=platform.python_version(),platform=platform.platform(),threads=torch.get_num_threads(),
            wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu_started,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,checks=checks,
            configs=configs,bundle_order=bundles,plan_sha256=hashlib.sha256((R.parent/'PLAN.md').read_bytes()).hexdigest())
(R/'environment.json').write_text(json.dumps(meta,indent=2))
print(json.dumps({k:meta[k] for k in ['wall_seconds','cpu_seconds','max_rss_kib']},indent=2))
