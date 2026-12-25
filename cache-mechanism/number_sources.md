# Article number sources

- Original L4 model, dtype, attention and configuration: `../results/gpu/0_6B/environment.json`.
- Original cell times and ratios: `../results/gpu/summary.csv`; exact outputs validated by `validation.txt`.
- Endpoint, three repeat ratios, exact bootstrap and log-t interval: `audit_summary.json`.
- BF16 row/pair counts, ranges and hash equality: `audit_summary.json`; source CSV and token files in `../results/gpu_bf16_exploratory/0_6B/`.
- CPU architecture, token sequence, versions, parameters and numerical equivalence: `environment.json` and `logits_width*_prompt*.npz`.
- CPU four cell ratios, pointwise intervals, architecture-size contrast and token-position counts: `summary.json`, computed from `raw.jsonl`.
- Earlier pretrained CPU pilot: `../results/cpu_protocol.md` and `../results/timings.csv`.
- New compute: pilot 15.49 seconds and main 60.55 seconds inside the measurement scripts, excluding Python imports; peak main RSS 649804 KiB (about 635 MiB). See both environment JSON files. Both runs used the shared resource wrapper with two threads.

The architecture-size contrast divides the wide off/on ratio by the narrow off/on ratio within each prompt and block, then averages prompt log ratios. Blocks, not individual modes, are bootstrapped. It does not compare absolute throughput between CPU and GPU.
