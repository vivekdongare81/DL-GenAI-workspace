# 09 — Embeddings and Vector Search: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Embeddings](#1-embeddings)
- [2. Vector search](#2-vector-search)

## 1. Embeddings

Notebook: [1-embeddings.ipynb](1-embeddings.ipynb)

### Must-know

**Q1. What is an embedding, in 30 seconds?**
A fixed-size vector of numbers that represents a text's meaning, produced by a model trained so that similar texts get nearby vectors.
They power semantic search, RAG retrieval, clustering, deduplication, classification and recommendations.

**Q2. How are sentence-embedding models trained?**
A transformer encoder with pooling (usually mean pooling) is fine-tuned with contrastive learning: matching pairs such as a question and its answer are pulled together,
and non-matching pairs in the batch are pushed apart.

**Q3. Cosine similarity vs dot product vs Euclidean distance?**
Cosine compares directions; the dot product also depends on length; Euclidean measures distance. For normalized vectors, dot product equals cosine and squared L2 equals 2 − 2·cosine,
so all three give the same ranking. Normalize at indexing time and use a dot product.

**Q4. Why does semantic search beat keyword search, and when does it lose?**
It matches meaning, so it finds answers worded differently (82% vs 32% recall@1 in the notebook). It can lose on exact terms: product codes, error IDs, names, rare jargon.
That's why production systems use hybrid search.

**Q5. How do you choose an embedding model?**
Shortlist models by language, input length, dimensions, speed and licence (or hosted APIs), check MTEB as a starting point, then measure recall and MRR on a few hundred of your own queries
with known answers. Pick the smallest model that meets the target.

**Q6. What are Recall@k and MRR?**
Recall@k: the share of queries whose correct document appears in the top k results. MRR (mean reciprocal rank): the average of 1/rank of the first correct result, rewarding correct answers near the top.

**Q7. What is a bi-encoder vs a cross-encoder?**
A bi-encoder embeds query and document separately, so documents are embedded once and search is fast. A cross-encoder reads the pair together and outputs a relevance score: more accurate but too slow for whole collections.
Use the bi-encoder to retrieve, the cross-encoder to re-rank the top results.

**Q8. How much storage do embeddings need?**
Documents × dimensions × bytes per number: 1M documents × 384 dims × 4 bytes ≈ 1.5 GB in float32, about 0.4 GB in int8. Larger models (1,536+ dims) multiply that.

### Tricky

**T1. You switched to a better embedding model for new documents only. What breaks?**
Search. Vectors from different models live in different spaces and can't be compared, so old and new documents won't rank sensibly against the same query vector. Re-embed the whole collection with the new model.

**T2. Does a higher MTEB score guarantee better results on your data?**
No. In the notebook the leaderboard-favoured BGE-small lost to MiniLM on our help-centre questions. Benchmarks average over many tasks and domains; always test on your own data.

**T3. Can you embed a 20-page document as one vector?**
You can, but most models truncate the input (MiniLM at 256 tokens), and one vector for many topics blurs them all. Split documents into chunks and embed each chunk (folder 10).

**T4. Does quantizing embeddings to int8 hurt search quality?**
Usually very little: in the notebook recall was unchanged, with 4x less storage. Binary quantization saves 32x but needs a re-scoring step with full-precision vectors to keep quality.

**T5. Why do some models need a "query:" prefix?**
They were trained asymmetrically: short queries and longer passages get different instructions, so the model knows which role each text plays. Leaving the prefix out (or adding it to documents) can lower quality; follow the model card.

### Scenario

**S1. Search works for natural questions but fails for product codes like "SKU-48213".**
Embeddings are weak on exact identifiers. Add keyword search (BM25) and combine the two (hybrid search with reciprocal rank fusion, 09.2), or route queries that look like IDs to an exact lookup.

**S2. Your users write in Hindi and English, often mixed. What do you change?**
Use a multilingual embedding model (for example multilingual-e5 or BGE-M3), and evaluate it on real mixed-language queries. English-only models put Hindi text in poorly organized parts of the space.

**S3. You must embed 50 million documents. What do you plan for?**
Throughput (batch encoding on GPUs, a smaller model), storage (dimensions, int8 or Matryoshka truncation), an approximate nearest-neighbour index (09.2),
a pipeline that embeds only new or changed documents, and versioning so that a model change triggers a full re-embed.

## 2. Vector search

Notebook: [2-vector-search.ipynb](2-vector-search.ipynb)

### Must-know

**Q1. How does vector search work, in 30 seconds?**
Documents are embedded once and stored in an index. A query is embedded with the same model, and the index returns the k most similar vectors (highest cosine or dot product).
Small collections use exact search; large ones use an approximate nearest-neighbour index such as HNSW, usually combined with metadata filters and keyword search.

**Q2. Exact vs approximate nearest-neighbour search?**
Exact search compares the query with every vector: perfect recall, cost grows linearly with the collection. ANN indexes look at only a small, promising part, giving tens to hundreds of times the speed
for a little lost recall. Exact is fine up to roughly a few hundred thousand vectors.

**Q3. How does HNSW work, and what are its main settings?**
It builds a layered graph where each vector links to its near neighbours; a search starts in the sparse top layer and walks greedily towards the query, layer by layer.
`M` (links per node) trades memory and build time for recall; `efSearch` (candidates explored per query) trades latency for recall.

**Q4. How does IVF work?**
k-means splits the vectors into `nlist` clusters (a training step). Each vector is stored in its cluster's list, and a query scans only the `nprobe` closest clusters.
More probes give higher recall and slower queries.

**Q5. What is product quantization?**
A compression method: split each vector into sub-vectors and store only the index of the nearest learned centroid for each, so 1,536 bytes become a few dozen.
Distances become approximate; re-scoring the top candidates with full vectors recovers most of the accuracy.

**Q6. How do you measure an ANN index?**
Recall@k against exact search (the share of the true top k it returns), latency per query (p50 and p99), throughput, memory and build time. Tune the settings to reach a recall target at the lowest cost.

**Q7. Pre-filtering vs post-filtering?**
Post-filtering searches first and removes results that fail the filter, so it can return too few or none. Pre-filtering restricts the search to matching vectors, so it always fills the top k.
Vector databases implement filtered search inside the index.

**Q8. What is hybrid search, and how are the results combined?**
Running keyword search (BM25) and vector search together and merging the results, so both exact terms and paraphrases are found. Common merges: reciprocal rank fusion (sum of 1/(60 + rank))
and weighted score fusion with normalized scores. A reranker often re-orders the merged list.

**Q9. pgvector vs a dedicated vector database?**
pgvector keeps vectors in Postgres next to the rest of your data, with SQL filters, joins and transactions: ideal if you already run Postgres and have up to millions of vectors.
Dedicated databases (Qdrant, Weaviate, Milvus) offer faster filtered search, hybrid search and horizontal scaling at the cost of another system to run.

### Tricky

**T1. Does hybrid search always beat pure vector search?**
No. In the notebook, plain RRF lowered recall@1 on paraphrased questions because BM25's confidently wrong answers got equal votes. Weighted fusion matched the best of both. Measure on your queries and tune the fusion.

**T2. Your HNSW index has recall 0.99 in testing but users miss results that have a strict filter. Why?**
With heavy filtering, the graph walk may not reach enough matching vectors (or the system post-filters a small candidate set). Use the database's filtered search, increase `ef` for filtered queries,
or partition the data by the filter (for example one collection or index per tenant).

**T3. You deleted documents, but they still appear in results. How?**
Many indexes, HNSW especially, mark deletions instead of removing nodes, or the application deleted from the document store but not from the vector index. Delete by id in the index, and verify that the cleanup or compaction runs.

**T4. Is FAISS a vector database?**
No. It's a library of indexes that lives inside your process: no persistence, metadata filtering, access control or API on its own. Vector databases build those features around indexes like these.

**T5. Why can't you compare the cosine similarity from two different embedding models?**
Each model has its own vector space and score distribution; a 0.8 from one model means nothing for another. Even within one model, a fixed similarity threshold should be calibrated on your data.

### Scenario

**S1. You're building search over 100,000 help articles with Postgres already in use.**
Use pgvector with an HNSW index, plus Postgres full-text search or BM25 for hybrid search, combined with RRF or weighted fusion. Store the model name with the vectors, and measure recall on a labelled set of queries.

**S2. A multi-tenant SaaS app must never show one customer's documents to another.**
Enforce tenant filters inside the search on every query (pre-filtering on tenant id, ideally in the database's access layer), or use separate collections or namespaces per tenant for strict isolation.
Never rely on the LLM or post-filtering for access control, and test it with cross-tenant queries.

**S3. Search latency grew from 20 ms to 400 ms as the collection reached 10 million vectors.**
Check whether the system fell back to exact search (a missing or unused ANN index), whether heavy filters disable the index path, and whether memory forces disk reads.
Add or tune an HNSW index (`ef`), quantize the vectors to fit in memory, shard the collection, and watch p99 latency per query type.

