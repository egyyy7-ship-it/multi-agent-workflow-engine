# Hybrid search A/B experiment (fictional demo data)

The experiment ran for two weeks in September 2026 on 2,000 help-center sessions per arm. The control arm used keyword search (BM25). The variant used hybrid search: BM25 combined with vector embeddings through reciprocal rank fusion.

Control search success rate: 54%
Hybrid search success rate: 68%
Control zero-result rate: 22%
Hybrid zero-result rate: 9%
Control search latency p95: 95 ms
Hybrid search latency p95: 180 ms

The largest gains came from queries that contain error codes and from paraphrased questions. Latency rose because every query now also runs an embedding lookup.
