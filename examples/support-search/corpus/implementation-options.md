# Implementation options for vector search (fictional demo data)

Two ways to run the vector side of hybrid search were evaluated by the platform team.

Option A uses a managed vector database service. It needs a new vendor contract and a data pipeline to keep the index in sync.

Managed vector database monthly cost: $450
Managed vector database migration effort: 3 engineer-weeks

Option B adds the pgvector extension to the existing PostgreSQL cluster that already stores help-center articles, so no new vendor is needed.

pgvector monthly infrastructure cost: $60
pgvector migration effort: 1.5 engineer-weeks
