# Initialization and continuation sensitivity

The decision rule is in the dated section of [PLAN.md](../PLAN.md), saved before timing. Six fresh weight/token bundles retain both architectures and all input lengths from the earlier CPU probe. Six paired blocks per bundle give 288 timing rows; cache order is balanced within each cell and cell order is shuffled. Correctness forwards also warm both modes. Timings include prefill and the Python forward loop, excluding initialization and correctness checks.

The primary contrast divides the larger architecture's off/on ratio by the smaller architecture's ratio, geometrically averaging both prompt lengths and all blocks within each bundle. The confidence interval uses the six bundle log contrasts, with Student-t critical value and five degrees of freedom. The blocks are not treated as independent initializations. Weights and continuations vary together, so the control cannot assign sensitivity to either separately. These remain random-weight probes in one CPU session, with no language-quality or serving-performance claim.

`raw.jsonl` contains each timed mode; `tokens_bundle*.json` contains exact inputs; `logits_*.npz` contains both modes' outputs from all correctness forwards. `environment.json` records architecture configurations, library versions, numerical errors, resource use and the plan hash. `summary.json` is derived by `analyze.py`.

Reproduce in a fresh folder at the same repository depth, copying both scripts first (benchmark refuses to overwrite raw outputs):

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python initialization-control/benchmark.py
python initialization-control/analyze.py
```

Use the CPU dependencies recorded in `../cache-mechanism/requirements.txt`; exact versions for this run are recorded in `environment.json`. No downloads are required. The measurement used the shared CPU resource wrapper. See `run.log` for completion and resource counts.

## Result

The direction replicated under the frozen rule: contrast 2.7828, 95% log-t interval 2.3586–3.2833; all six bundle endpoints exceed one (range 2.4789–3.7114). Maximum absolute logit difference was 0.00000369549, below 0.0001. The interval is wider than the earlier fixed-input timing interval. Sequential bundles leave initialization/continuation changes entangled with session drift; the spread cannot be assigned to seeds alone.

Measured resource use: 562.54 seconds elapsed and 1,118.11 process CPU seconds (18.64 CPU-minutes), excluding imports; peak RSS 648,564 KiB (633.36 MiB). The pre-run estimate was optimistic, but actual use stayed within the allowed CPU and memory budgets. No GPU was used.
