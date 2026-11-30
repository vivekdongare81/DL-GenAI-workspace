# 09 — Embeddings and Vector Search: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Embeddings](#1-embeddings)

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
