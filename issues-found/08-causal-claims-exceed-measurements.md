# Causal claims exceed the measurements

## Evidence and impact

The saved L4 data contain total generation times and an input-shape check, but no CPU/GPU profiler trace. Flat cached throughput is consistent with fixed overhead; it does not establish that Python or kernel launches dominate. BF16 and FP32 were measured in separate runs, and the longest paired BF16 continuation differs across cache modes. Precision is therefore an informative sensitivity check, not a fully controlled causal ablation.

The earlier issue titles overstate three diagnoses: overhead dominance is unmeasured; different CPU and GPU ratios are not a contradiction; floating-point effects are a plausible explanation for token divergence, not an isolated cause.

## Fix and status

The revised article distinguishes observations from explanations and reports the CPU architecture-size probe separately. Earlier issue records are retained as historical notes; this correction supersedes their categorical causal statements. GPU profiling and fresh-session replication remain unperformed. No original measurements were changed.
