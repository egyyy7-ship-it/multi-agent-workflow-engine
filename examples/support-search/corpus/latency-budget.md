# Help center latency budget (fictional demo data)

The web platform team sets latency budgets for every customer-facing surface. Budgets are measured at the 95th percentile over a rolling seven-day window.

Help center page latency budget p95: 300 ms
Search latency budget p95: 200 ms

A feature that exceeds its budget must ship behind a flag until it is optimised. Search is allowed the larger share of the page budget because results are rendered on the server.
