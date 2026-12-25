# Controlled cache mechanism and uncertainty audit

Read the frozen design in [PLAN.md](../PLAN.md). Existing measurements are read-only inputs. `audit.py` validates and summarizes the L4 data. `benchmark.py --pilot` runs two excluded timing blocks; `benchmark.py` runs twelve new blocks with randomized cell order and balanced mode order. `analyze.py` produces bootstrap intervals and the figure from raw JSON lines.

The CPU model is a randomly initialized, two-layer Qwen3 architecture with a reduced vocabulary. It is a mechanism probe, not a pretrained model benchmark. Inputs and continuations are fixed, identical token IDs across cache modes. Do not compare its absolute throughput with the original GPU result.

Run with Python, torch, transformers, numpy, scipy and matplotlib; exact installed versions are saved in environment.json. Use two BLAS/PyTorch threads. Timing excludes model initialization, input construction and correctness checks, but includes Python forward-loop overhead and prefill. Outputs checkpoint after each mode. Completed output files are protected against accidental overwrite.

## Reproduce

From the repository root:

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python cache-mechanism/audit.py
python cache-mechanism/benchmark.py --pilot
python cache-mechanism/benchmark.py
python cache-mechanism/analyze.py
```

The timing scripts refuse to overwrite their outputs. For a new measurement, copy the scripts into a fresh directory at the same repository depth. The analyzer checks completeness, balanced order and saved logit equivalence. `requirements.txt` records the installed numerical-library versions; a compatible CPU PyTorch build is required. No model download or external service is used.

The primary new contrast is architecture size (width, head counts and MLP size change together). The four cell intervals are pointwise, not simultaneous. The probe has one initialization and one synthetic token sequence, and twelve timing blocks; it does not have twelve independent trained models or prompts.
