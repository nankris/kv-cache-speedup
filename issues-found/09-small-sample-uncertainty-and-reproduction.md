# Small-sample uncertainty and reproduction

## Evidence and impact

The L4 endpoint has three paired repeats, not sixty independent observations. Its exact percentile-bootstrap bounds equal the observed extrema. Increasing bootstrap draws cannot supply missing workload or session replication. The old analysis scripts also embed fixed editorial conclusions and should not generate prose for changed datasets without review.

## Fix and status

`cache-mechanism/audit.py` invokes the read-only raw validator before calculating the endpoint and an assumption-dependent log-t sensitivity interval. It reports all paired BF16 cells, including the mismatch. `cache-mechanism/benchmark.py` saves an excluded pilot, twelve balanced blocks per CPU cell, input tokens, correctness logits and environment metadata. `cache-mechanism/analyze.py` derives tables and figures from those raw measurements. The new scripts use repository-relative paths. Original results remain unchanged. The new CPU intervals still quantify local timing variation only.

The new analyzer was also invoked before the final timing block had finished; its completeness assertion stopped analysis without writing a partial summary. After all 96 rows were present, validation and analysis passed. No timing run failed and no partial result was used.
