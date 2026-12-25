# Number audit — 2026-10-26

385 checks: all OK; 0 numerical mismatches and 0 numerical fixes. Counts include repeated number occurrences in both candidate versions, table fields, figure metadata and all plotted observations/interval endpoints. Model/hardware/precision names and image indices are explicitly classified rather than treated as measured quantities. Spelled-out counts are included; rhetorical enumerations and equality references are distinguished from results.

The starting candidate and existing backup had identical SHA-256 hashes. Input hashes are recorded in `input_hashes.json`; neither the backup nor original post was changed. Every historical value retained or removed during tightening is covered below. Values are compared at displayed precision. Multiple values in a row's recomputation cell reflect repeated rounded values or design contexts, not uncertainty bounds unless stated.

Independent recomputation: `recompute.py` reads the original CSVs, validates saved token hashes, rebuilds paired ratios, enumerates the L4 bootstrap, computes the log-t interval, and rebuilds the CPU bootstrap with its saved seed. All CPU summary fields agree within 1e-12. `raw_validation.txt` additionally checks all saved FP32 outputs across repeats and memory accounting. New control: `../initialization-control/analyze.py` verifies all 288 rows, mode order, saved logit tensors and the frozen bundle-level endpoint. Design settings are traced to saved environment/configuration and protocol files because they are not estimated quantities.

Figures: both existing images and the replacement table were visually inspected. The replacement table uses the unchanged, verified `cache-mechanism/table.csv`; only its title and explanatory metadata were narrowed. No data correction was required. Table confidence endpoints, means and configuration cells are individually listed below. All scatter points and error-bar endpoints are checked; axis ticks are presentation coordinates defined by the plotting script.

| Claim / occurrence | Value in post or figure | Source file (relative to repository) | Recomputed value / verification | OK/FIXED |
|---|---|---|---|---|
| starting candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16  | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| starting candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16 run. A controll | 1.93 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| starting candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16 run. A controlled CPU fo | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16 run. A controlled CPU follow-up shows  | 1 | results/gpu_bf16_exploratory/0_6B/timings.csv | BF16 pair ratios round to 1 at zero decimal places; or equality reference | OK |
| starting candidate, line 3:  gave 1.93× in FP32 and roughly 1× in a partial BF16 run. A controlled CPU follow-up shows why saved computati | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| starting candidate, line 5: I turned off the KV cache in Qwen3-0.6B and expected generation to take at least five times as lo | Qwen3-0.6B | results/gpu/0_6B/environment.json | Qwen/Qwen3-0.6B (model name, not measured parameter count) | OK |
| starting candidate, line 5: 3-0.6B and expected generation to take at least five times as long. On an NVIDIA L4, my combined FP32 result w | five | README.md (historical rule) | 5× hypothesis/threshold; not an observed quantity | OK |
| starting candidate, line 5:  take at least five times as long. On an NVIDIA L4, my combined FP32 result was 1.93×. In the incomplete | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| starting candidate, line 5: ive times as long. On an NVIDIA L4, my combined FP32 result was 1.93×. In the incomplete BF16 run, the pai | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 5:  On an NVIDIA L4, my combined FP32 result was 1.93×. In the incomplete BF16 run, the paired ratios were  | 1.93 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| starting candidate, line 5: ed FP32 result was 1.93×. In the incomplete BF16 run, the paired ratios were 1.003–1.022×. | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| starting candidate, line 5: e incomplete BF16 run, the paired ratios were 1.003–1.022×. | 1.003 | results/gpu_bf16_exploratory/0_6B/timings.csv | 1.002872473290379 | OK |
| starting candidate, line 5: mplete BF16 run, the paired ratios were 1.003–1.022×. | 1.022 | results/gpu_bf16_exploratory/0_6B/timings.csv | 1.0220502314714508 | OK |
| starting candidate, line 9:  smaller, controlled CPU experiment to separate two questions: how much work does caching remove, and how m | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 13: > Original measurement: at 256 output tokens, cache-off took 1.16× as long with a 64-tok | 256 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 256 (saved token length/configuration) | OK |
| starting candidate, line 13: urement: at 256 output tokens, cache-off took 1.16× as long with a 64-token prompt and 3.20× with a 512-toke | 1.16 | results/gpu/0_6B/timings.csv | 1.1637177914812846 | OK |
| starting candidate, line 13: put tokens, cache-off took 1.16× as long with a 64-token prompt and 3.20× with a 512-token prompt, in FP32 o | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| starting candidate, line 13: f took 1.16× as long with a 64-token prompt and 3.20× with a 512-token prompt, in FP32 on one L4. | 3.20 | results/gpu/0_6B/timings.csv | 3.1986716957017642 | OK |
| starting candidate, line 13: as long with a 64-token prompt and 3.20× with a 512-token prompt, in FP32 on one L4. | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| starting candidate, line 13: en prompt and 3.20× with a 512-token prompt, in FP32 on one L4. | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 13: t and 3.20× with a 512-token prompt, in FP32 on one L4. | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 13: d 3.20× with a 512-token prompt, in FP32 on one L4. | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| starting candidate, line 15: Uncertainty check: their combined endpoint is 1.929×. A 95% log-t interval is 1.902–1.958×, based on just thr | 1.929 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| starting candidate, line 15: y check: their combined endpoint is 1.929×. A 95% log-t interval is 1.902–1.958×, based on just three pair | 95 | cache-mechanism/environment.json (sum saved input lengths); PLAN.md; cache-mechanism/analyze.py; initialization-control/analyze.py | 95; 95% confidence level (design), or 95 cached positions when specified | OK |
| starting candidate, line 15: ned endpoint is 1.929×. A 95% log-t interval is 1.902–1.958×, based on just three paired repeats—not a populati | 1.902 | results/gpu/0_6B/timings.csv | 1.9015007319934067 | OK |
| starting candidate, line 15: dpoint is 1.929×. A 95% log-t interval is 1.902–1.958×, based on just three paired repeats—not a population of  | 1.958 | results/gpu/0_6B/timings.csv | 1.9575859734187353 | OK |
| starting candidate, line 15: % log-t interval is 1.902–1.958×, based on just three paired repeats—not a population of workloads. | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| starting candidate, line 17: dentical token sequences on CPU, cache-off took 2.07–17.19× as long across four cells using two untrained arch | 2.07 | cache-mechanism/raw.jsonl | 2.0737302986719808 | OK |
| starting candidate, line 17: cal token sequences on CPU, cache-off took 2.07–17.19× as long across four cells using two untrained architectu | 17.19 | cache-mechanism/raw.jsonl | 17.186110527992486 | OK |
| starting candidate, line 17:  CPU, cache-off took 2.07–17.19× as long across four cells using two untrained architectures. Increasing archi | four | cache-mechanism/raw.jsonl | 4 width/prompt cells | OK |
| starting candidate, line 17: ook 2.07–17.19× as long across four cells using two untrained architectures. Increasing architecture size inc | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 17: rchitecture size increased the cache benefit by 2.57× [2.49, 2.65], averaged geometrically across the two prom | 2.57 | cache-mechanism/raw.jsonl | 2.5740569120701577 | OK |
| starting candidate, line 17: ture size increased the cache benefit by 2.57× [2.49, 2.65], averaged geometrically across the two prompt leng | 2.49 | cache-mechanism/raw.jsonl | 2.4913040816004273 | OK |
| starting candidate, line 17: ize increased the cache benefit by 2.57× [2.49, 2.65], averaged geometrically across the two prompt lengths. | 2.65 | cache-mechanism/raw.jsonl | 2.648681782473851 | OK |
| starting candidate, line 17: [2.49, 2.65], averaged geometrically across the two prompt lengths. | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 23: A decoder generates one token at a time. Each layer needs attention keys and valu | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 27: ## What I measured on the L4 | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| starting candidate, line 29: The original test used Qwen3-0.6B, batch one, greedy Hugging Face `generate`, SDPA attentio | Qwen3-0.6B | results/gpu/0_6B/environment.json | Qwen/Qwen3-0.6B (model name, not measured parameter count) | OK |
| starting candidate, line 29: The original test used Qwen3-0.6B, batch one, greedy Hugging Face `generate`, SDPA attention and no co | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 29:  attention and no compilation. The prompts were two lengths of the same repeated paragraph. Output lengths we | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 31:  token IDs in the cached and uncached runs. The BF16 run violated that rule, so I changed the main comparison  | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| starting candidate, line 31:  that rule, so I changed the main comparison to FP32 with TF32 disabled. All 60 FP32 timings completed, an | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 31: , so I changed the main comparison to FP32 with TF32 disabled. All 60 FP32 timings completed, and the save | TF32 | results/gpu/0_6B/environment.json | tf32=false | OK |
| starting candidate, line 31: in comparison to FP32 with TF32 disabled. All 60 FP32 timings completed, and the saved outputs match acr | 60 | results/gpu/0_6B/timings.csv | 60 | OK |
| starting candidate, line 31: comparison to FP32 with TF32 disabled. All 60 FP32 timings completed, and the saved outputs match across m | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 33: performance question. The result describes this FP32 configuration; it is not a typical reduced-precision serv | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 35: At 256 output tokens: | 256 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 256 (saved token length/configuration) | OK |
| starting candidate, line 37: - With a 64-token prompt, mean time rose from 9.81 to 11.42 secon | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| starting candidate, line 37: th a 64-token prompt, mean time rose from 9.81 to 11.42 seconds: 1.164×. | 9.81 | results/gpu/0_6B/timings.csv | 9.809862772333418 | OK |
| starting candidate, line 37: 4-token prompt, mean time rose from 9.81 to 11.42 seconds: 1.164×. | 11.42 | results/gpu/0_6B/timings.csv | 11.415919791000022 | OK |
| starting candidate, line 37: ean time rose from 9.81 to 11.42 seconds: 1.164×. | 1.164 | results/gpu/0_6B/timings.csv | 1.1637177914812846 | OK |
| starting candidate, line 38: - With a 512-token prompt, it rose from 9.82 to 31.42 seconds:  | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| starting candidate, line 38: - With a 512-token prompt, it rose from 9.82 to 31.42 seconds: 3.199×. | 9.82 | results/gpu/0_6B/timings.csv | 9.821769045333326 | OK |
| starting candidate, line 38:  a 512-token prompt, it rose from 9.82 to 31.42 seconds: 3.199×. | 31.42 | results/gpu/0_6B/timings.csv | 31.417328985666625 | OK |
| starting candidate, line 38: pt, it rose from 9.82 to 31.42 seconds: 3.199×. | 3.199 | results/gpu/0_6B/timings.csv | 3.1986716957017642 | OK |
| starting candidate, line 40:  averages the ratios geometrically across those two prompt lengths and then across repeats. It is 1.929×. | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 40: prompt lengths and then across repeats. It is 1.929×. It is not a traffic-weighted estimate for an applicat | 1.929 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| starting candidate, line 42: The three repeat endpoints were 1.942, 1.921 and 1.925×. The or | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| starting candidate, line 42: The three repeat endpoints were 1.942, 1.921 and 1.925×. The original percentile-bootstrap in | 1.942 | results/gpu/0_6B/timings.csv | 1.9422375980490196 | OK |
| starting candidate, line 42: The three repeat endpoints were 1.942, 1.921 and 1.925×. The original percentile-bootstrap interval, | 1.921 | results/gpu/0_6B/timings.csv | 1.9210630538383289 | OK |
| starting candidate, line 42:  three repeat endpoints were 1.942, 1.921 and 1.925×. The original percentile-bootstrap interval, 1.921–1 | 1.925 | results/gpu/0_6B/timings.csv | 1.9247841579949252 | OK |
| starting candidate, line 42: . The original percentile-bootstrap interval, 1.921–1.942×, has bounds equal to the observed extrema. I add | 1.921 | results/gpu/0_6B/timings.csv | 1.9210630538383289 | OK |
| starting candidate, line 42: original percentile-bootstrap interval, 1.921–1.942×, has bounds equal to the observed extrema. I added a S | 1.942 | results/gpu/0_6B/timings.csv | 1.9422375980490196 | OK |
| starting candidate, line 42: . I added a Student-t interval on log ratios: 1.902–1.958×. That calculation assumes independent, approxima | 1.902 | results/gpu/0_6B/timings.csv | 1.9015007319934067 | OK |
| starting candidate, line 42: ded a Student-t interval on log ratios: 1.902–1.958×. That calculation assumes independent, approximately n | 1.958 | results/gpu/0_6B/timings.csv | 1.9575859734187353 | OK |
| starting candidate, line 42: pendent, approximately normal log-ratio errors; three observations cannot establish those assumptions. | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| starting candidate, line 44: Both intervals exclude my arbitrary five-times threshold. Neither tells me how much another prompt | five | README.md (historical rule) | 5× hypothesis/threshold; not an observed quantity | OK |
| starting candidate, line 46: image index | 1 | article image manifest | sequential figure identifier (not a measurement) | OK |
| starting candidate, line 51: The BF16 run contains 17 timing rows, enough for eight compl | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| starting candidate, line 51: The BF16 run contains 17 timing rows, enough for eight complete cache-on/off p | 17 | results/gpu_bf16_exploratory/0_6B/timings.csv | 17 | OK |
| starting candidate, line 51: 6 run contains 17 timing rows, enough for eight complete cache-on/off pairs, each measured once. Their  | eight | results/gpu_bf16_exploratory/0_6B/timings.csv | 8 complete pairs | OK |
| starting candidate, line 51: , each measured once. Their ratios range from 1.003 to 1.022×. Seven pairs have identical output hashes; th | 1.003 | results/gpu_bf16_exploratory/0_6B/timings.csv | 1.002872473290379 | OK |
| starting candidate, line 51: asured once. Their ratios range from 1.003 to 1.022×. Seven pairs have identical output hashes; the 512-pro | 1.022 | results/gpu_bf16_exploratory/0_6B/timings.csv | 1.0220502314714508 | OK |
| starting candidate, line 51: e. Their ratios range from 1.003 to 1.022×. Seven pairs have identical output hashes; the 512-prompt/256-ou | Seven | results/gpu_bf16_exploratory/0_6B/timings.csv | 7 matching pairs | OK |
| starting candidate, line 51: . Seven pairs have identical output hashes; the 512-prompt/256-output pair does not. | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| starting candidate, line 51: rs have identical output hashes; the 512-prompt/256-output pair does not. | 256 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 256 (saved token length/configuration) | OK |
| starting candidate, line 53: That last pair took about 9.54 seconds cached and 9.75 seconds uncached. It is useful  | 9.54 | results/gpu_bf16_exploratory/0_6B/timings.csv | 9.53965795199997 | OK |
| starting candidate, line 53:  last pair took about 9.54 seconds cached and 9.75 seconds uncached. It is useful evidence that the appare | 9.75 | results/gpu_bf16_exploratory/0_6B/timings.csv | 9.750009618000036 | OK |
| starting candidate, line 53: identical-output control. I do not pool it with FP32 or attach a repeat-based confidence interval to it. | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 55: In FP32, the 512-prompt/512-output cell reached 4.05×. The pa | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 55: In FP32, the 512-prompt/512-output cell reached 4.05×. The partial BF1 | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| starting candidate, line 55: In FP32, the 512-prompt/512-output cell reached 4.05×. The partial BF16 run does  | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| starting candidate, line 55:  FP32, the 512-prompt/512-output cell reached 4.05×. The partial BF16 run does not establish that length t | 4.05 | results/gpu/0_6B/timings.csv | 4.052100366676266 | OK |
| starting candidate, line 55: /512-output cell reached 4.05×. The partial BF16 run does not establish that length trend. It also cannot  | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| starting candidate, line 59:  wanted a mechanism test that did not depend on two greedy generations staying identical. | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 61: I built two untrained, two-layer Qwen3 architecture probes, with  | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 61: I built two untrained, two-layer Qwen3 architecture probes, with hidden widths 1 | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 61: I built two untrained, two-layer Qwen3 architecture probes, with hidden widths 128 and 1,024 | Qwen3 | cache-mechanism/benchmark.py | Qwen3Config architecture name | OK |
| starting candidate, line 61: en3 architecture probes, with hidden widths 128 and 1,024 and a reduced vocabulary. The larger configur | 128 | cache-mechanism/benchmark.py; cache-mechanism/environment.json | 128 (hidden width) | OK |
| starting candidate, line 61: itecture probes, with hidden widths 128 and 1,024 and a reduced vocabulary. The larger configuration also | 1,024 | cache-mechanism/benchmark.py; cache-mechanism/environment.json | 1024 (hidden width) | OK |
| starting candidate, line 61: idth ablation and not a benchmark of pretrained Qwen3-0.6B. | Qwen3-0.6B | results/gpu/0_6B/environment.json | Qwen/Qwen3-0.6B (model name, not measured parameter count) | OK |
| starting candidate, line 63:  fixed pseudorandom token sequence. Each runs 32 forward steps, with prompt lengths of 64 or 512 token | 32 | cache-mechanism/environment.json; cache-mechanism/raw.jsonl | 32 saved forward steps; also original pilot output length | OK |
| starting candidate, line 63:  32 forward steps, with prompt lengths of 64 or 512 tokens, retaining only the final-position logits | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| starting candidate, line 63: forward steps, with prompt lengths of 64 or 512 tokens, retaining only the final-position logits. Both  | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| starting candidate, line 63: aining only the final-position logits. Both use FP32, SDPA and two CPU threads. | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 63:  final-position logits. Both use FP32, SDPA and two CPU threads. | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| starting candidate, line 65: After an excluded pilot, I ran 12 paired blocks per cell, shuffled cell order within bloc | 12 | cache-mechanism/raw.jsonl | 12 unique block labels per cell | OK |
| starting candidate, line 65:  largest absolute difference across modes was 0.00000304, below the frozen 0.0001 tolerance. | 0.00000304 | cache-mechanism/logits_width*_prompt*.npz | 3.039836883544922e-06 | OK |
| starting candidate, line 65: ss modes was 0.00000304, below the frozen 0.0001 tolerance. | 0.0001 | PLAN.md; cache-mechanism/benchmark.py | 0.0001 (design tolerance) | OK |
| starting candidate, line 67: image index | 2 | article image manifest | sequential figure identifier (not a measurement) | OK |
| starting candidate, line 68: means of paired timings. Intervals resample the twelve blocks and measure local timing variation only. | twelve | cache-mechanism/raw.jsonl | 12 paired blocks per cell | OK |
| starting candidate, line 70: The accounting is revealing. For the 64-token prompt, the cached path processes 95 token positi | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| starting candidate, line 70: he 64-token prompt, the cached path processes 95 token positions across the 32 forwards; the uncached pa | 95 | cache-mechanism/environment.json | sum cached input lengths = 95 | OK |
| starting candidate, line 70: ath processes 95 token positions across the 32 forwards; the uncached path processes 2,544. That is  | 32 | cache-mechanism/environment.json; cache-mechanism/raw.jsonl | 32 saved forward steps; also original pilot output length | OK |
| starting candidate, line 70:  the 32 forwards; the uncached path processes 2,544. That is 26.78× as many positions, yet the elapsed- | 2,544 | cache-mechanism/environment.json (sum saved input lengths) | 2544 | OK |
| starting candidate, line 70: he uncached path processes 2,544. That is 26.78× as many positions, yet the elapsed-time ratios are onl | 26.78 | cache-mechanism/environment.json (sum uncached / sum cached input lengths) | 26.778947368421054 | OK |
| starting candidate, line 70: sitions, yet the elapsed-time ratios are only 2.07× and 5.14× for the smaller and larger architectures | 2.07 | cache-mechanism/raw.jsonl | 2.0737302986719808 | OK |
| starting candidate, line 70: he elapsed-time ratios are only 2.07× and 5.14× for the smaller and larger architectures. | 5.14 | cache-mechanism/raw.jsonl | 5.136059215849091 | OK |
| starting candidate, line 72: For the 512-token prompt, the counts are 543 versus 16,880, or  | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| starting candidate, line 72: For the 512-token prompt, the counts are 543 versus 16,880, or 31.09×. The measured time ratios  | 543 | cache-mechanism/environment.json (sum saved input lengths) | 543 | OK |
| starting candidate, line 72: e 512-token prompt, the counts are 543 versus 16,880, or 31.09×. The measured time ratios are 6.42×  | 16,880 | cache-mechanism/environment.json (sum saved input lengths) | 16880 | OK |
| starting candidate, line 72: mpt, the counts are 543 versus 16,880, or 31.09×. The measured time ratios are 6.42× and 17.19× | 31.09 | cache-mechanism/environment.json (sum uncached / sum cached input lengths) | 31.086556169429098 | OK |
| starting candidate, line 72: , or 31.09×. The measured time ratios are 6.42× and 17.19×. | 6.42 | cache-mechanism/raw.jsonl | 6.4242001021945825 | OK |
| starting candidate, line 72: . The measured time ratios are 6.42× and 17.19×. | 17.19 | cache-mechanism/raw.jsonl | 17.186110527992486 | OK |
| starting candidate, line 74: ons also need not cost the same per position as single-token operations, and both paths pay execution overhead. | single | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 76: The frozen architecture-size contrast was 2.57× [2.49, 2.65]: the geometric mean of the larger model's | 2.57 | cache-mechanism/raw.jsonl | 2.5740569120701577 | OK |
| starting candidate, line 76:  frozen architecture-size contrast was 2.57× [2.49, 2.65]: the geometric mean of the larger model's slowdo | 2.49 | cache-mechanism/raw.jsonl | 2.4913040816004273 | OK |
| starting candidate, line 76: n architecture-size contrast was 2.57× [2.49, 2.65]: the geometric mean of the larger model's slowdown div | 2.65 | cache-mechanism/raw.jsonl | 2.648681782473851 | OK |
| starting candidate, line 76: n, across prompt lengths. Its interval excludes one. In this CPU probe, changing architecture size changes th | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 78: y which overhead or kernel limited the original L4 run. | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| starting candidate, line 82: nerated-token identity pushed the main run into FP32, where the timing ratios looked very different. Fixed con | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| starting candidate, line 84: rdict. The wider interval still sits well below five. The bigger uncertainty is which workloads the measuremen | five | README.md (historical rule) | 5× hypothesis/threshold; not an observed quantity | OK |
| starting candidate, line 84: he measurement represents, and no resampling of three timings can answer that. | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| starting candidate, line 88: The L4 result uses one pretrained model, one synthetic prompt fa | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| starting candidate, line 88: The L4 result uses one pretrained model, one synthetic prompt family, one sessio | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 88: The L4 result uses one pretrained model, one synthetic prompt family, one session and three repeats pe | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 88:  pretrained model, one synthetic prompt family, one session and three repeats per cell. Prompt and output len | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 88: l, one synthetic prompt family, one session and three repeats per cell. Prompt and output lengths were not rand | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| starting candidate, line 90: ts, a small vocabulary, fixed continuations and one initialization per architecture. Its twelve blocks improv | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 90: ns and one initialization per architecture. Its twelve blocks improve timing measurement, not workload diversity | twelve | cache-mechanism/raw.jsonl | 12 paired blocks per cell | OK |
| starting candidate, line 90: timing measurement, not workload diversity. The four cell intervals are pointwise; the architecture-size contr | four | cache-mechanism/raw.jsonl | 4 width/prompt cells | OK |
| starting candidate, line 92: e earlier pretrained CPU pilot completed only three of 48 planned rows. Its 6.21× ratio came from one m | three | results/timings.csv | 3 completed pilot rows | OK |
| starting candidate, line 92:  pretrained CPU pilot completed only three of 48 planned rows. Its 6.21× ratio came from one matched | 48 | results/cpu_protocol.md | 2 prompts × 4 outputs × 3 repeats × 2 modes = 48 planned rows | OK |
| starting candidate, line 92: pleted only three of 48 planned rows. Its 6.21× ratio came from one matched pair at 64 prompt tokens a | 6.21 | results/timings.csv | 6.211420822198655 | OK |
| starting candidate, line 92: 8 planned rows. Its 6.21× ratio came from one matched pair at 64 prompt tokens and 32 output tokens. It | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| starting candidate, line 92: s 6.21× ratio came from one matched pair at 64 prompt tokens and 32 output tokens. It remains a pilot, s | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| starting candidate, line 92: e from one matched pair at 64 prompt tokens and 32 output tokens. It remains a pilot, separate from the new  | 32 | cache-mechanism/environment.json; cache-mechanism/raw.jsonl | 32 saved forward steps; also original pilot output length | OK |
| starting candidate, line 96: sive inference, but I would not use this post's 1.93× as a capacity-planning constant. | 1.93 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| starting candidate, line 100:  measured latency. The cache did its job in the L4 test. The measurement did not establish where all the rem | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| starting candidate, line 104: urements are in `results/gpu/` and `results/gpu_bf16_exploratory/`. The new plan, raw CPU timings, saved logit | bf16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| final candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16  | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| final candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16 run. CPU probes | 1.93 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| final candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16 run. CPU probes show why | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| final candidate, line 3: My L4 test gave 1.93× in FP32 and roughly 1× in a partial BF16 run. CPU probes show why saved computa | 1 | results/gpu_bf16_exploratory/0_6B/timings.csv | BF16 pair ratios round to 1 at zero decimal places; or equality reference | OK |
| final candidate, line 3:  gave 1.93× in FP32 and roughly 1× in a partial BF16 run. CPU probes show why saved computation is not a speed | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| final candidate, line 5: I turned off the KV cache in Qwen3-0.6B and expected generation to take at least five times as lo | Qwen3-0.6B | results/gpu/0_6B/environment.json | Qwen/Qwen3-0.6B (model name, not measured parameter count) | OK |
| final candidate, line 5: 3-0.6B and expected generation to take at least five times as long. On an NVIDIA L4, my combined FP32 result w | five | README.md (historical rule) | 5× hypothesis/threshold; not an observed quantity | OK |
| final candidate, line 5:  take at least five times as long. On an NVIDIA L4, my combined FP32 result was 1.93×. In an incomplete  | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| final candidate, line 5: ive times as long. On an NVIDIA L4, my combined FP32 result was 1.93×. In an incomplete BF16 run, paired r | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| final candidate, line 5:  On an NVIDIA L4, my combined FP32 result was 1.93×. In an incomplete BF16 run, paired ratios were 1.003 | 1.93 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| final candidate, line 5: ned FP32 result was 1.93×. In an incomplete BF16 run, paired ratios were 1.003–1.022×. | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| final candidate, line 5: In an incomplete BF16 run, paired ratios were 1.003–1.022×. | 1.003 | results/gpu_bf16_exploratory/0_6B/timings.csv | 1.002872473290379 | OK |
| final candidate, line 5: incomplete BF16 run, paired ratios were 1.003–1.022×. | 1.022 | results/gpu_bf16_exploratory/0_6B/timings.csv | 1.0220502314714508 | OK |
| final candidate, line 11: - L4 measurement: at 256 output tokens, cache-off took 1.1 | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| final candidate, line 11: - L4 measurement: at 256 output tokens, cache-off took 1.16× as long with a 64 | 256 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 256 (saved token length/configuration) | OK |
| final candidate, line 11: ement: at 256 output tokens, cache-off took 1.16× as long with a 64-token prompt and 3.20× with a 51 | 1.16 | results/gpu/0_6B/timings.csv | 1.1637177914812846 | OK |
| final candidate, line 11: tokens, cache-off took 1.16× as long with a 64-token prompt and 3.20× with a 512-token prompt, in FP | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| final candidate, line 11:  1.16× as long with a 64-token prompt and 3.20× with a 512-token prompt, in FP32. | 3.20 | results/gpu/0_6B/timings.csv | 3.1986716957017642 | OK |
| final candidate, line 11: ong with a 64-token prompt and 3.20× with a 512-token prompt, in FP32. | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| final candidate, line 11: rompt and 3.20× with a 512-token prompt, in FP32. | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| final candidate, line 12: - Combined endpoint: 1.929×, with a 95% log-t interval of 1.902–1.958×, from j | 1.929 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| final candidate, line 12: - Combined endpoint: 1.929×, with a 95% log-t interval of 1.902–1.958×, from just three pair | 95 | cache-mechanism/environment.json (sum saved input lengths); PLAN.md; cache-mechanism/analyze.py; initialization-control/analyze.py | 95; 95% confidence level (design), or 95 cached positions when specified | OK |
| final candidate, line 12: t: 1.929×, with a 95% log-t interval of 1.902–1.958×, from just three paired repeats. | 1.902 | results/gpu/0_6B/timings.csv | 1.9015007319934067 | OK |
| final candidate, line 12: 1.929×, with a 95% log-t interval of 1.902–1.958×, from just three paired repeats. | 1.958 | results/gpu/0_6B/timings.csv | 1.9575859734187353 | OK |
| final candidate, line 12: % log-t interval of 1.902–1.958×, from just three paired repeats. | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| final candidate, line 15: ## Results: one L4 configuration | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 15: ## Results: one L4 configuration | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| final candidate, line 17: I used Qwen3-0.6B, batch one, greedy Hugging Face `generate`, SDPA attentio | Qwen3-0.6B | results/gpu/0_6B/environment.json | Qwen/Qwen3-0.6B (model name, not measured parameter count) | OK |
| final candidate, line 17: I used Qwen3-0.6B, batch one, greedy Hugging Face `generate`, SDPA attention and no co | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 17: SDPA attention and no compilation. Prompts were two lengths of the same repeated paragraph. Output lengths we | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| final candidate, line 19: entical generated token IDs across cache modes. BF16 violated that rule, so I switched the main comparison to  | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| final candidate, line 19: that rule, so I switched the main comparison to FP32 with TF32 disabled. All 60 FP32 timings completed; sa | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| final candidate, line 19:  so I switched the main comparison to FP32 with TF32 disabled. All 60 FP32 timings completed; saved output | TF32 | results/gpu/0_6B/environment.json | tf32=false | OK |
| final candidate, line 19: in comparison to FP32 with TF32 disabled. All 60 FP32 timings completed; saved outputs match across mode | 60 | results/gpu/0_6B/timings.csv | 60 | OK |
| final candidate, line 19: comparison to FP32 with TF32 disabled. All 60 FP32 timings completed; saved outputs match across modes and | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| final candidate, line 21: At 256 output tokens: | 256 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 256 (saved token length/configuration) | OK |
| final candidate, line 23: - 64-token prompt: mean time rose from 9.81 to 11.42 secon | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| final candidate, line 23: - 64-token prompt: mean time rose from 9.81 to 11.42 seconds, a 1.164× geometric mean paired ra | 9.81 | results/gpu/0_6B/timings.csv | 9.809862772333418 | OK |
| final candidate, line 23: 4-token prompt: mean time rose from 9.81 to 11.42 seconds, a 1.164× geometric mean paired ratio. | 11.42 | results/gpu/0_6B/timings.csv | 11.415919791000022 | OK |
| final candidate, line 23: n time rose from 9.81 to 11.42 seconds, a 1.164× geometric mean paired ratio. | 1.164 | results/gpu/0_6B/timings.csv | 1.1637177914812846 | OK |
| final candidate, line 24: - 512-token prompt: mean time rose from 9.82 to 31.42 secon | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| final candidate, line 24: - 512-token prompt: mean time rose from 9.82 to 31.42 seconds, a 3.199× geometric mean paired ra | 9.82 | results/gpu/0_6B/timings.csv | 9.821769045333326 | OK |
| final candidate, line 24: 2-token prompt: mean time rose from 9.82 to 31.42 seconds, a 3.199× geometric mean paired ratio. | 31.42 | results/gpu/0_6B/timings.csv | 31.417328985666625 | OK |
| final candidate, line 24: n time rose from 9.82 to 31.42 seconds, a 3.199× geometric mean paired ratio. | 3.199 | results/gpu/0_6B/timings.csv | 3.1986716957017642 | OK |
| final candidate, line 26: across repeats. It is not traffic-weighted. The three observations were 1.942, 1.921 and 1.925×. | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| final candidate, line 26: traffic-weighted. The three observations were 1.942, 1.921 and 1.925×. | 1.942 | results/gpu/0_6B/timings.csv | 1.9422375980490196 | OK |
| final candidate, line 26: -weighted. The three observations were 1.942, 1.921 and 1.925×. | 1.921 | results/gpu/0_6B/timings.csv | 1.9210630538383289 | OK |
| final candidate, line 26:  The three observations were 1.942, 1.921 and 1.925×. | 1.925 | results/gpu/0_6B/timings.csv | 1.9247841579949252 | OK |
| final candidate, line 28: The original bootstrap interval, 1.921–1.942×, spans exactly the observed extrema. The wider l | 1.921 | results/gpu/0_6B/timings.csv | 1.9210630538383289 | OK |
| final candidate, line 28: The original bootstrap interval, 1.921–1.942×, spans exactly the observed extrema. The wider log-t i | 1.942 | results/gpu/0_6B/timings.csv | 1.9422375980490196 | OK |
| final candidate, line 28: pendent, approximately normal log-ratio errors; three observations cannot establish those assumptions. Both exc | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| final candidate, line 28: sh those assumptions. Both exclude my arbitrary five-times threshold for this configuration. | five | README.md (historical rule) | 5× hypothesis/threshold; not an observed quantity | OK |
| final candidate, line 30: image index | 1 | article image manifest | sequential figure identifier (not a measurement) | OK |
| final candidate, line 31: Left: all three L4 endpoint observations and the 95% log-t interval. Righ | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| final candidate, line 31: Left: all three L4 endpoint observations and the 95% log-t interval. Right:  | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| final candidate, line 31: eft: all three L4 endpoint observations and the 95% log-t interval. Right: all twelve paired ratios per CPU  | 95 | cache-mechanism/environment.json (sum saved input lengths); PLAN.md; cache-mechanism/analyze.py; initialization-control/analyze.py | 95; 95% confidence level (design), or 95 cached positions when specified | OK |
| final candidate, line 31: rvations and the 95% log-t interval. Right: all twelve paired ratios per CPU cell, geometric means and pointwise | twelve | cache-mechanism/raw.jsonl | 12 paired blocks per cell | OK |
| final candidate, line 35: The partial BF16 run has 17 timing rows, giving eight complete pairs | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| final candidate, line 35: The partial BF16 run has 17 timing rows, giving eight complete pairs, each meas | 17 | results/gpu_bf16_exploratory/0_6B/timings.csv | 17 | OK |
| final candidate, line 35: rtial BF16 run has 17 timing rows, giving eight complete pairs, each measured once. Seven pairs have id | eight | results/gpu_bf16_exploratory/0_6B/timings.csv | 8 complete pairs | OK |
| final candidate, line 35: g eight complete pairs, each measured once. Seven pairs have identical output hashes; the 512-prompt/256-ou | Seven | results/gpu_bf16_exploratory/0_6B/timings.csv | 7 matching pairs | OK |
| final candidate, line 35: . Seven pairs have identical output hashes; the 512-prompt/256-output pair does not. That pair took 9.54 se | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| final candidate, line 35: rs have identical output hashes; the 512-prompt/256-output pair does not. That pair took 9.54 seconds cache | 256 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 256 (saved token length/configuration) | OK |
| final candidate, line 35: ompt/256-output pair does not. That pair took 9.54 seconds cached and 9.75 seconds uncached. | 9.54 | results/gpu_bf16_exploratory/0_6B/timings.csv | 9.53965795199997 | OK |
| final candidate, line 35: s not. That pair took 9.54 seconds cached and 9.75 seconds uncached. | 9.75 | results/gpu_bf16_exploratory/0_6B/timings.csv | 9.750009618000036 | OK |
| final candidate, line 37: In FP32, the 512-prompt/512-output cell reached 4.05×. The pa | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| final candidate, line 37: In FP32, the 512-prompt/512-output cell reached 4.05×. The partial BF1 | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| final candidate, line 37: In FP32, the 512-prompt/512-output cell reached 4.05×. The partial BF16 run does  | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| final candidate, line 37:  FP32, the 512-prompt/512-output cell reached 4.05×. The partial BF16 run does not establish that length t | 4.05 | results/gpu/0_6B/timings.csv | 4.052100366676266 | OK |
| final candidate, line 37: /512-output cell reached 4.05×. The partial BF16 run does not establish that length trend. Nor does it iso | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| final candidate, line 37: separate and attach no repeat-based interval to BF16. | BF16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| final candidate, line 43: To examine that distinction, I built two untrained, two-layer Qwen3 probes with hidden widths 12 | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| final candidate, line 43: xamine that distinction, I built two untrained, two-layer Qwen3 probes with hidden widths 128 and 1,024 a | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| final candidate, line 43: t distinction, I built two untrained, two-layer Qwen3 probes with hidden widths 128 and 1,024 and a reduced | Qwen3 | cache-mechanism/benchmark.py | Qwen3Config architecture name | OK |
| final candidate, line 43: ed, two-layer Qwen3 probes with hidden widths 128 and 1,024 and a reduced vocabulary. Attention-head coun | 128 | cache-mechanism/benchmark.py; cache-mechanism/environment.json | 128 (hidden width) | OK |
| final candidate, line 43: layer Qwen3 probes with hidden widths 128 and 1,024 and a reduced vocabulary. Attention-head counts and MLP | 1,024 | cache-mechanism/benchmark.py; cache-mechanism/environment.json | 1024 (hidden width) | OK |
| final candidate, line 45: eive identical pseudorandom continuations for 32 forward steps, with 64- or 512-token prompts, using | 32 | cache-mechanism/environment.json; cache-mechanism/raw.jsonl | 32 saved forward steps; also original pilot output length | OK |
| final candidate, line 45:  continuations for 32 forward steps, with 64- or 512-token prompts, using FP32, SDPA and two CPU thr | 64 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 64 (saved token length/configuration) | OK |
| final candidate, line 45: uations for 32 forward steps, with 64- or 512-token prompts, using FP32, SDPA and two CPU threads. Af | 512 | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json | 512 (saved token length/configuration) | OK |
| final candidate, line 45: eps, with 64- or 512-token prompts, using FP32, SDPA and two CPU threads. After an excluded pilot, I ran | FP32 | results/gpu/0_6B/environment.json; cache-mechanism/environment.json | float32 | OK |
| final candidate, line 45: 4- or 512-token prompts, using FP32, SDPA and two CPU threads. After an excluded pilot, I ran 12 paired b | two | cache-mechanism/benchmark.py; cache-mechanism/environment.json; results/gpu/0_6B/timings.csv | 2 architectures, layers, prompts, threads or cache modes as indicated; rhetorical questions are enumeration | OK |
| final candidate, line 45: o CPU threads. After an excluded pilot, I ran 12 paired blocks per cell, shuffling cell order and balanc | 12 | cache-mechanism/raw.jsonl | 12 unique block labels per cell | OK |
| final candidate, line 45: e ran first. Saved logits differed by at most 0.00000304, below the planned 0.0001 tolerance. | 0.00000304 | cache-mechanism/logits_width*_prompt*.npz | 3.039836883544922e-06 | OK |
| final candidate, line 45:  by at most 0.00000304, below the planned 0.0001 tolerance. | 0.0001 | PLAN.md; cache-mechanism/benchmark.py | 0.0001 (design tolerance) | OK |
| final candidate, line 47: image index | 2 | article image manifest | sequential figure identifier (not a measurement) | OK |
| final candidate, line 48: Original CPU probe: twelve paired blocks per cell. Times are arithmetic means; ratio | twelve | cache-mechanism/raw.jsonl | 12 paired blocks per cell | OK |
| final candidate, line 48: ithmetic means; ratios are geometric means. The 95% intervals measure local timing variation. | 95 | cache-mechanism/environment.json (sum saved input lengths); PLAN.md; cache-mechanism/analyze.py; initialization-control/analyze.py | 95; 95% confidence level (design), or 95 cached positions when specified | OK |
| final candidate, line 50: For the short prompt, cache-on processes 95 token positions across the forwards; cache-off processe | 95 | cache-mechanism/environment.json | sum cached input lengths = 95 | OK |
| final candidate, line 50: ns across the forwards; cache-off processes 2,544, or 26.78× as many. Yet elapsed-time ratios are 2 | 2,544 | cache-mechanism/environment.json (sum saved input lengths) | 2544 | OK |
| final candidate, line 50: e forwards; cache-off processes 2,544, or 26.78× as many. Yet elapsed-time ratios are 2.07× and 5 | 26.78 | cache-mechanism/environment.json (sum uncached / sum cached input lengths) | 26.778947368421054 | OK |
| final candidate, line 50: 26.78× as many. Yet elapsed-time ratios are 2.07× and 5.14× for the smaller and larger architectures | 2.07 | cache-mechanism/raw.jsonl | 2.0737302986719808 | OK |
| final candidate, line 50: ny. Yet elapsed-time ratios are 2.07× and 5.14× for the smaller and larger architectures. For the long | 5.14 | cache-mechanism/raw.jsonl | 5.136059215849091 | OK |
| final candidate, line 50: nd larger architectures. For the long prompt, 543 versus 16,880 positions gives 31.09× the work by th | 543 | cache-mechanism/environment.json (sum saved input lengths) | 543 | OK |
| final candidate, line 50: rchitectures. For the long prompt, 543 versus 16,880 positions gives 31.09× the work by this counting ru | 16,880 | cache-mechanism/environment.json (sum saved input lengths) | 16880 | OK |
| final candidate, line 50: prompt, 543 versus 16,880 positions gives 31.09× the work by this counting rule, against time ratios of | 31.09 | cache-mechanism/environment.json (sum uncached / sum cached input lengths) | 31.086556169429098 | OK |
| final candidate, line 50: by this counting rule, against time ratios of 6.42× and 17.19×. | 6.42 | cache-mechanism/raw.jsonl | 6.4242001021945825 | OK |
| final candidate, line 50: ng rule, against time ratios of 6.42× and 17.19×. | 17.19 | cache-mechanism/raw.jsonl | 17.186110527992486 | OK |
| final candidate, line 52: er, averaged geometrically across prompts—was 2.57× [2.49, 2.65]. Matrix shapes and execution overhead can | 2.57 | cache-mechanism/raw.jsonl | 2.5740569120701577 | OK |
| final candidate, line 52: raged geometrically across prompts—was 2.57× [2.49, 2.65]. Matrix shapes and execution overhead can affect | 2.49 | cache-mechanism/raw.jsonl | 2.4913040816004273 | OK |
| final candidate, line 52: geometrically across prompts—was 2.57× [2.49, 2.65]. Matrix shapes and execution overhead can affect the t | 2.65 | cache-mechanism/raw.jsonl | 2.648681782473851 | OK |
| final candidate, line 52: tions to time. This probe does not identify the L4 bottleneck. | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| final candidate, line 56: Twelve timing blocks still meant one weight initialization and o | Twelve | cache-mechanism/raw.jsonl | 12 paired blocks per cell | OK |
| final candidate, line 56: Twelve timing blocks still meant one weight initialization and one token sequence. I checked t | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 56: locks still meant one weight initialization and one token sequence. I checked that dependency with six fres | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 56: oken sequence. I checked that dependency with six fresh weight/token bundles, each with six balanced pa | six | initialization-control/raw.jsonl; initialization-control/summary.json | 6 fresh bundles; 6 blocks each; bundle contrast inference n=6 | OK |
| final candidate, line 56: six fresh weight/token bundles, each with six balanced paired blocks per cell: 288 timings. I fix | six | initialization-control/raw.jsonl; initialization-control/summary.json | 6 fresh bundles; 6 blocks each; bundle contrast inference n=6 | OK |
| final candidate, line 56: with six balanced paired blocks per cell: 288 timings. I fixed the decision rule before running and t | 288 | initialization-control/raw.jsonl; initialization-control/summary.json | 288 | OK |
| final candidate, line 58: dle preserved the direction. The contrast was 2.78×, with a 95% log-t interval of 2.36–3.28×; individu | 2.78 | initialization-control/raw.jsonl; initialization-control/summary.json | 2.782815737889048 | OK |
| final candidate, line 58: direction. The contrast was 2.78×, with a 95% log-t interval of 2.36–3.28×; individual bundle values | 95 | cache-mechanism/environment.json (sum saved input lengths); PLAN.md; cache-mechanism/analyze.py; initialization-control/analyze.py | 95; 95% confidence level (design), or 95 cached positions when specified | OK |
| final candidate, line 58: t was 2.78×, with a 95% log-t interval of 2.36–3.28×; individual bundle values ranged from 2.48× to  | 2.36 | initialization-control/raw.jsonl; initialization-control/summary.json | 2.3586393384334854 | OK |
| final candidate, line 58:  2.78×, with a 95% log-t interval of 2.36–3.28×; individual bundle values ranged from 2.48× to 3.71× | 3.28 | initialization-control/raw.jsonl; initialization-control/summary.json | 3.2832757873809837 | OK |
| final candidate, line 58: 3.28×; individual bundle values ranged from 2.48× to 3.71×. Every numerical check passed. | 2.48 | initialization-control/raw.jsonl; initialization-control/summary.json | 2.478886451595653 | OK |
| final candidate, line 58: individual bundle values ranged from 2.48× to 3.71×. Every numerical check passed. | 3.71 | initialization-control/raw.jsonl; initialization-control/summary.json | 3.711358034415089 | OK |
| final candidate, line 64: The L4 result covers one pretrained model, one synthetic prompt  | L4 | results/gpu/0_6B/environment.json | NVIDIA L4 (hardware name) | OK |
| final candidate, line 64: The L4 result covers one pretrained model, one synthetic prompt family, one sessio | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 64: The L4 result covers one pretrained model, one synthetic prompt family, one session and three repeats pe | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 64:  pretrained model, one synthetic prompt family, one session and three repeats per cell. The original protocol | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 64: l, one synthetic prompt family, one session and three repeats per cell. The original protocol's claimed timing  | three | results/gpu/0_6B/timings.csv | 3 paired repeats per cell | OK |
| final candidate, line 66: ful generated answers. All fresh bundles ran in one session. Their log-t interval relies on assumptions six b | one | results/gpu/0_6B/timings.csv; cache-mechanism/environment.json; initialization-control/environment.json | 1 model/session/initialization or pair as specified; ratio 1 denotes equality; one-token steps are saved in input lengths | OK |
| final candidate, line 66: ion. Their log-t interval relies on assumptions six bundles cannot validate. Original cell intervals are poin | six | initialization-control/raw.jsonl; initialization-control/summary.json | 6 fresh bundles; 6 blocks each; bundle contrast inference n=6 | OK |
| final candidate, line 74: riginal data in `results/gpu/` and `results/gpu_bf16_exploratory/`; CPU timings and logits in `cache-mechanism | bf16 | results/gpu_bf16_exploratory/0_6B/environment.json | bfloat16 | OK |
| Table PNG source row 1, numeric field 1 | 128 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 128 | OK |
| Table PNG source row 1, numeric field 2 | 64 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 64 | OK |
| Table PNG source row 1, numeric field 3 | 0.022 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 0.02192899058339511 | OK |
| Table PNG source row 1, numeric field 4 | 0.045 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 0.045263138499914625 | OK |
| Table PNG source row 1, numeric field 5 | 2.07 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 2.0737302986719808 | OK |
| Table PNG source row 1, numeric field 6 | 1.99 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 1.9866574125557634 | OK |
| Table PNG source row 1, numeric field 7 | 2.14 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 2.1442677910743315 | OK |
| Table PNG source row 2, numeric field 1 | 128 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 128 | OK |
| Table PNG source row 2, numeric field 2 | 512 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 512 | OK |
| Table PNG source row 2, numeric field 3 | 0.028 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 0.028494475916621315 | OK |
| Table PNG source row 2, numeric field 4 | 0.183 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 0.1830868921667085 | OK |
| Table PNG source row 2, numeric field 5 | 6.42 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 6.4242001021945825 | OK |
| Table PNG source row 2, numeric field 6 | 6.31 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 6.305325080540172 | OK |
| Table PNG source row 2, numeric field 7 | 6.53 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 6.532353435270671 | OK |
| Table PNG source row 3, numeric field 1 | 1024 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 1024 | OK |
| Table PNG source row 3, numeric field 2 | 64 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 64 | OK |
| Table PNG source row 3, numeric field 3 | 0.105 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 0.10536493799990392 | OK |
| Table PNG source row 3, numeric field 4 | 0.539 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 0.5391109313332739 | OK |
| Table PNG source row 3, numeric field 5 | 5.14 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 5.136059215849091 | OK |
| Table PNG source row 3, numeric field 6 | 4.85 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 4.853063096459723 | OK |
| Table PNG source row 3, numeric field 7 | 5.38 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 5.375107713864279 | OK |
| Table PNG source row 4, numeric field 1 | 1024 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 1024 | OK |
| Table PNG source row 4, numeric field 2 | 512 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 512 | OK |
| Table PNG source row 4, numeric field 3 | 0.201 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 0.2011441932499262 | OK |
| Table PNG source row 4, numeric field 4 | 3.455 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 3.455334987750007 | OK |
| Table PNG source row 4, numeric field 5 | 17.19 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 17.186110527992486 | OK |
| Table PNG source row 4, numeric field 6 | 16.85 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 16.85429756324425 | OK |
| Table PNG source row 4, numeric field 7 | 17.53 | cache-mechanism/raw.jsonl; cache-mechanism/table.csv | 17.53289491119968 | OK |
| original table: forward steps | 32 | cache-mechanism/raw.jsonl | 32 | OK |
| original table: paired blocks | 12 | cache-mechanism/raw.jsonl | 12 | OK |
| original table: confidence level | 95% | cache-mechanism/analyze.py | quantiles 0.025 and 0.975 | OK |
| original table: CPU threads | two | cache-mechanism/environment.json | 2 | OK |
| original table: precision | FP32 | cache-mechanism/benchmark.py | torch default float32 | OK |
| replacement table: forward steps | 32 | cache-mechanism/raw.jsonl | 32 | OK |
| replacement table: paired blocks | 12 | cache-mechanism/raw.jsonl | 12 | OK |
| replacement table: confidence level | 95% | cache-mechanism/analyze.py | quantiles 0.025 and 0.975 | OK |
| replacement table: CPU threads | two | cache-mechanism/environment.json | 2 | OK |
| replacement table: precision | FP32 | cache-mechanism/benchmark.py | torch default float32 | OK |
| original table subtitle: layers | two | cache-mechanism/benchmark.py | num_hidden_layers=2 | OK |
| Uncertainty plot point: width 128, prompt 64, block 0 | 2.0602750437801647 | cache-mechanism/raw.jsonl | 2.0602750437801647 | OK |
| Uncertainty plot point: width 128, prompt 64, block 1 | 2.185372208304814 | cache-mechanism/raw.jsonl | 2.185372208304814 | OK |
| Uncertainty plot point: width 128, prompt 64, block 2 | 2.0120397639349403 | cache-mechanism/raw.jsonl | 2.0120397639349403 | OK |
| Uncertainty plot point: width 128, prompt 64, block 3 | 2.160621369886299 | cache-mechanism/raw.jsonl | 2.160621369886299 | OK |
| Uncertainty plot point: width 128, prompt 64, block 4 | 2.22693325230963 | cache-mechanism/raw.jsonl | 2.22693325230963 | OK |
| Uncertainty plot point: width 128, prompt 64, block 5 | 2.0963260523415155 | cache-mechanism/raw.jsonl | 2.0963260523415155 | OK |
| Uncertainty plot point: width 128, prompt 64, block 6 | 2.08480188284413 | cache-mechanism/raw.jsonl | 2.08480188284413 | OK |
| Uncertainty plot point: width 128, prompt 64, block 7 | 2.1828280045226482 | cache-mechanism/raw.jsonl | 2.1828280045226482 | OK |
| Uncertainty plot point: width 128, prompt 64, block 8 | 1.9282740539156769 | cache-mechanism/raw.jsonl | 1.9282740539156769 | OK |
| Uncertainty plot point: width 128, prompt 64, block 9 | 1.7190132752590592 | cache-mechanism/raw.jsonl | 1.7190132752590592 | OK |
| Uncertainty plot point: width 128, prompt 64, block 10 | 2.118124165219593 | cache-mechanism/raw.jsonl | 2.118124165219593 | OK |
| Uncertainty plot point: width 128, prompt 64, block 11 | 2.166265533831041 | cache-mechanism/raw.jsonl | 2.166265533831041 | OK |
| Uncertainty plot point: width 128, prompt 512, block 0 | 6.367825381231065 | cache-mechanism/raw.jsonl | 6.367825381231065 | OK |
| Uncertainty plot point: width 128, prompt 512, block 1 | 6.355608129087899 | cache-mechanism/raw.jsonl | 6.355608129087899 | OK |
| Uncertainty plot point: width 128, prompt 512, block 2 | 6.439571441858751 | cache-mechanism/raw.jsonl | 6.439571441858751 | OK |
| Uncertainty plot point: width 128, prompt 512, block 3 | 6.466573790734313 | cache-mechanism/raw.jsonl | 6.466573790734313 | OK |
| Uncertainty plot point: width 128, prompt 512, block 4 | 6.442622517604859 | cache-mechanism/raw.jsonl | 6.442622517604859 | OK |
| Uncertainty plot point: width 128, prompt 512, block 5 | 6.4978637356095765 | cache-mechanism/raw.jsonl | 6.4978637356095765 | OK |
| Uncertainty plot point: width 128, prompt 512, block 6 | 6.502922549776344 | cache-mechanism/raw.jsonl | 6.502922549776344 | OK |
| Uncertainty plot point: width 128, prompt 512, block 7 | 6.0062195618107594 | cache-mechanism/raw.jsonl | 6.0062195618107594 | OK |
| Uncertainty plot point: width 128, prompt 512, block 8 | 6.093057599464084 | cache-mechanism/raw.jsonl | 6.093057599464084 | OK |
| Uncertainty plot point: width 128, prompt 512, block 9 | 6.672888568305304 | cache-mechanism/raw.jsonl | 6.672888568305304 | OK |
| Uncertainty plot point: width 128, prompt 512, block 10 | 6.568484215240228 | cache-mechanism/raw.jsonl | 6.568484215240228 | OK |
| Uncertainty plot point: width 128, prompt 512, block 11 | 6.714162844641796 | cache-mechanism/raw.jsonl | 6.714162844641796 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 0 | 4.803604302932472 | cache-mechanism/raw.jsonl | 4.803604302932472 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 1 | 5.339506175849252 | cache-mechanism/raw.jsonl | 5.339506175849252 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 2 | 5.124610416127036 | cache-mechanism/raw.jsonl | 5.124610416127036 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 3 | 5.271706120594926 | cache-mechanism/raw.jsonl | 5.271706120594926 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 4 | 5.60880718260637 | cache-mechanism/raw.jsonl | 5.60880718260637 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 5 | 5.319154330922018 | cache-mechanism/raw.jsonl | 5.319154330922018 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 6 | 4.995320091170669 | cache-mechanism/raw.jsonl | 4.995320091170669 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 7 | 5.500347335694174 | cache-mechanism/raw.jsonl | 5.500347335694174 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 8 | 5.403772809926927 | cache-mechanism/raw.jsonl | 5.403772809926927 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 9 | 4.8089411848075345 | cache-mechanism/raw.jsonl | 4.8089411848075345 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 10 | 4.012077722953637 | cache-mechanism/raw.jsonl | 4.012077722953637 | OK |
| Uncertainty plot point: width 1024, prompt 64, block 11 | 5.6898062509620795 | cache-mechanism/raw.jsonl | 5.6898062509620795 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 0 | 17.328599365490213 | cache-mechanism/raw.jsonl | 17.328599365490213 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 1 | 18.49111734837229 | cache-mechanism/raw.jsonl | 18.49111734837229 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 2 | 17.83135984746766 | cache-mechanism/raw.jsonl | 17.83135984746766 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 3 | 17.426529285157077 | cache-mechanism/raw.jsonl | 17.426529285157077 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 4 | 16.08758256705013 | cache-mechanism/raw.jsonl | 16.08758256705013 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 5 | 16.764349609420236 | cache-mechanism/raw.jsonl | 16.764349609420236 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 6 | 16.516888127935303 | cache-mechanism/raw.jsonl | 16.516888127935303 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 7 | 17.26134332960738 | cache-mechanism/raw.jsonl | 17.26134332960738 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 8 | 17.044529627497294 | cache-mechanism/raw.jsonl | 17.044529627497294 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 9 | 17.39169912568514 | cache-mechanism/raw.jsonl | 17.39169912568514 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 10 | 17.469696848406056 | cache-mechanism/raw.jsonl | 17.469696848406056 | OK |
| Uncertainty plot point: width 1024, prompt 512, block 11 | 16.746208979815822 | cache-mechanism/raw.jsonl | 16.746208979815822 | OK |
| Uncertainty plot L4 point 1 | 1.9422375980490196 | results/gpu/0_6B/timings.csv | 1.9422375980490196 | OK |
| Uncertainty plot L4 point 2 | 1.9210630538383289 | results/gpu/0_6B/timings.csv | 1.9210630538383289 | OK |
| Uncertainty plot L4 point 3 | 1.9247841579949252 | results/gpu/0_6B/timings.csv | 1.9247841579949252 | OK |
| Uncertainty plot CPU cell 1 center | 2.0737302986719808 | cache-mechanism/raw.jsonl | 2.0737302986719808 | OK |
| Uncertainty plot CPU cell 1 lower | 1.9866574125557634 | cache-mechanism/raw.jsonl | 1.9866574125557634 | OK |
| Uncertainty plot CPU cell 1 upper | 2.1442677910743315 | cache-mechanism/raw.jsonl | 2.1442677910743315 | OK |
| Uncertainty plot CPU cell 2 center | 6.4242001021945825 | cache-mechanism/raw.jsonl | 6.4242001021945825 | OK |
| Uncertainty plot CPU cell 2 lower | 6.305325080540172 | cache-mechanism/raw.jsonl | 6.305325080540172 | OK |
| Uncertainty plot CPU cell 2 upper | 6.532353435270671 | cache-mechanism/raw.jsonl | 6.532353435270671 | OK |
| Uncertainty plot CPU cell 3 center | 5.136059215849091 | cache-mechanism/raw.jsonl | 5.136059215849091 | OK |
| Uncertainty plot CPU cell 3 lower | 4.853063096459723 | cache-mechanism/raw.jsonl | 4.853063096459723 | OK |
| Uncertainty plot CPU cell 3 upper | 5.375107713864279 | cache-mechanism/raw.jsonl | 5.375107713864279 | OK |
| Uncertainty plot CPU cell 4 center | 17.186110527992486 | cache-mechanism/raw.jsonl | 17.186110527992486 | OK |
| Uncertainty plot CPU cell 4 lower | 16.85429756324425 | cache-mechanism/raw.jsonl | 16.85429756324425 | OK |
| Uncertainty plot CPU cell 4 upper | 17.53289491119968 | cache-mechanism/raw.jsonl | 17.53289491119968 | OK |
| Uncertainty plot L4 center | 1.929339566119907 | results/gpu/0_6B/timings.csv | 1.929339566119907 | OK |
| Uncertainty plot L4 lower | 1.9015007319934067 | results/gpu/0_6B/timings.csv | 1.9015007319934067 | OK |
| Uncertainty plot L4 upper | 1.9575859734187353 | results/gpu/0_6B/timings.csv | 1.9575859734187353 | OK |
| Uncertainty plot axis/title/label | 1.88 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 1.90 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 1.92 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 1.94 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 1.96 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 1.98 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 2.5 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 5.0 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 7.5 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 10.0 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 12.5 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 15.0 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 17.5 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 128 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 64 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 512 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 1024 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 12 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
| Uncertainty plot axis/title/label | 95 | cache-mechanism/analyze.py | axis tick or design label; plotted data checked separately | OK |
