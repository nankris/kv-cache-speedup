# KV cache: separating saved work from elapsed time

## Follow-up plan — 2026-10-24

The existing L4 measurements are retained unchanged. The new CPU work cannot establish GPU overhead dominance or typical serving performance.

### CPU: uncertainty and precision sensitivity audit

Hypothesis: the amended FP32 endpoint remains below five under a log-scale Student-t interval, but its three-repeat bootstrap understates the scope of uncertainty. Validate all raw GPU rows first; calculate repeat-level geometric means and a two-sided 95% log-t interval (df=2). Report all three observations and both prompt-specific endpoints. Inspect every available paired BF16 cell, including token divergence; never pool precisions. Frozen rule: describe the threshold as excluded only for this configuration if the log-t upper bound is below five. Sample size is fixed at three existing repeats; no new power is claimed. Compute: less than one CPU minute. A bound crossing five would remove the original threshold conclusion.

### CPU: controlled cache and width ablation

Hypothesis: caching reduces repeated token-position work, while the time ratio depends on matrix size even with identical input continuations. Use randomly initialized Qwen3 architecture, two layers, vocabulary 256, FP32 SDPA, batch one, widths 128 and 1024, intermediate size three times width, head dimension 64, four query heads and two KV heads at width 128, sixteen query heads and eight KV heads at width 1024. These are untrained mechanism probes, not Qwen3-0.6B performance measurements. Fixed pseudorandom tokens remove generation divergence. Prompt lengths 64 and 512, 32 forward steps. Cache on sends the prompt then one token per step; cache off sends the full growing prefix. Retain only the final-position logits in both modes.

Pilot: two paired blocks per cell, saved separately and excluded from inference. Full run: twelve paired blocks per cell; shuffle cell order within each block and balance mode order exactly across blocks. Warm every cell and mode. Save every timing immediately and save actual input lengths plus final-position logits for an untimed correctness check. Fail the mechanism comparison if max absolute logit difference exceeds 0.0001. No forced sleep or synthetic overhead.

Frozen endpoints: per-cell geometric mean off/on ratio with 95% paired percentile bootstrap (20,000 resamples); width interaction is the geometric mean across prompt lengths of wide/narrow ratios within each block. Claim a width effect only if its 95% interval excludes one. Resample whole blocks. No claim of prompt or hardware generalization. With twelve blocks, a log-ratio SD of 0.10 gives an approximate 95% half-width of 6%; a roughly 10% effect has useful power (normal approximation), but the pilot may show this assumption is optimistic. Do not resize based on observed effects. Budget: up to 30 CPU minutes, two threads, less than 3 GB RAM; if pilot projects beyond that, document a reduced design before the full run. A null interaction would remove a matrix-size explanation from the CPU discussion. Neither outcome diagnoses the L4 bottleneck.

No GPU run is required for this scoped article. Profiling and fresh-session replication remain limitations rather than promised results.

Pilot feasibility: all four cells passed the 0.0001 logit tolerance. The slowest uncached timing was under four seconds; the twelve-block run fits comfortably inside the budget. Proceed without resizing. Interpretation clarification before full scoring: the width contrast also changes attention-head counts and intermediate width as specified above. It is an architecture-size ablation, not an isolated hidden-width effect.


## 2026-10-26 second pass

Missing control: the architecture-size contrast has only one weight initialization and one synthetic token sequence. Test whether it survives jointly changing both, without changing either architecture or the timing harness. This controls dependence on that particular initialization/continuation; it cannot isolate their individual effects or establish trained-model behavior.

Frozen before generating new timings: six bundles, weight seeds 101 through 106 and token seeds 201 through 206. Retain the original two architectures, prompt lengths 64 and 512, 32 forwards, FP32 SDPA, batch one and two CPU threads. Run six paired blocks per bundle, shuffle cells within blocks and balance cache-first order three/three per cell. Randomize bundle order using seed 20261026. Warm and save both modes' logits for every bundle/cell. All max absolute logit differences must be <=0.0001; otherwise mark the comparison invalid and report the failure. No stopping on significance or replacement bundles.

Primary endpoint: within each bundle, geometrically average wide/narrow off/on timing ratios across both prompts and six blocks. Across the six bundle endpoints, report geometric mean and two-sided 95% Student-t interval on logs (df=5). Treat bundles, not the 36 blocks, as the inference units. Call the direction replicated only if all six bundle endpoints exceed one AND the interval lower bound exceeds one AND every numerical check passes. Otherwise describe it as unconfirmed (or invalid on numerical failure). This is a same-session sensitivity control, not independent hardware/session replication.

Save raw timing rows, input token IDs, architecture configurations, numerical outputs, environment, resource usage, per-bundle endpoints and summary in initialization-control/. Do not pool new timings into the earlier estimates. Estimated elapsed compute under five minutes, under ten CPU-minutes and under 1 GB RAM; enforce the shared CPU wrapper and two-thread limit.
