# 06 — Transformers: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Tokenization](#1-tokenization)
- [2. Attention from scratch](#2-attention-from-scratch)
- [3. Training a tiny GPT](#3-training-a-tiny-gpt)

## 1. Tokenization

Notebook: [1-tokenization.ipynb](1-tokenization.ipynb)

### Must-know

**Q1. What is tokenization, and why do LLMs use subwords, in 30 seconds?**
Tokenization splits text into units and maps each to an integer id from a fixed vocabulary; the model only sees ids. Characters make sequences too long and words make the vocabulary huge
with many unknowns. Subwords (BPE, WordPiece, Unigram) keep frequent words whole and build rare ones from pieces, giving a manageable vocabulary, reasonable sequence lengths and no unknown words with byte-level BPE.

**Q2. How does BPE work?**
Start with single bytes (or characters) as the vocabulary. Repeatedly count adjacent token pairs in the training corpus and merge the most frequent pair into a new token,
until the vocabulary reaches the target size. Encoding applies the learned merges in order; decoding concatenates the bytes.

**Q3. BPE vs WordPiece vs Unigram?**
BPE merges the most frequent pair. WordPiece merges the pair that most increases the corpus likelihood and marks word-internal pieces with `##` (BERT).
Unigram starts with a large vocabulary and prunes the least useful tokens by likelihood (SentencePiece, T5). All produce subword vocabularies; byte-level BPE dominates modern LLMs.

**Q4. Why byte-level BPE?**
Starting from the 256 bytes means any string in any language, including emoji and code, can be encoded, so there's never an unknown token.

**Q5. What are special tokens and the attention mask?**
Reserved tokens with roles the model learned in training: `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, BOS/EOS, `<|endoftext|>`, and chat markers.
The attention mask marks real tokens (1) versus padding (0), so attention and the loss ignore the padding.

**Q6. What is a chat template, and why does it matter?**
The exact text format, with role markers and special tokens, that a chat model was fine-tuned on. Prompts built in a different format are out of distribution and get worse answers,
so use `apply_chat_template` or the provider's API.

**Q7. Why do LLMs struggle to count the letters in "strawberry" or to do arithmetic?**
They see tokens, not letters: "strawberry" is a few multi-letter tokens. Numbers are split into chunks that don't match place value.
Fixes include digit-level tokenization, chain-of-thought that spells things out, or calling a tool such as a calculator or code.

**Q8. Why does the same text cost more tokens in Hindi than in English?**
Tokenizers learn merges from their training data. If it's mostly English, Devanagari text gets few merges and is split into many small pieces, sometimes one token per character or even per byte.
Larger, multilingual vocabularies (o200k) bring Hindi close to English (section 7).

**Q9. How do you choose a vocabulary size?**
Larger vocabularies shorten sequences and cover more languages fairly, but enlarge the embedding and output layers and leave rare tokens undertrained.
Smaller ones are cheaper per token but produce longer sequences. Modern multilingual LLMs use roughly 128k–256k.

**Q10. Can you change the tokenizer when fine-tuning a pretrained model?**
Not freely: the embedding matrix is indexed by the tokenizer's ids, so a different tokenizer breaks the mapping. You can add a few new tokens (and resize the embeddings),
but they start untrained. To change tokenizers completely you'd need substantial further training.

**Q11. How would you estimate the cost of an LLM feature?**
Count tokens with the model's own tokenizer on realistic inputs and outputs (prompt, retrieved context, answer), multiply by the per-token prices for input and output,
and by the expected request volume. Don't rely on "4 characters per token" for non-English text or code.

**Q12. What's the difference between `tokenize`, `encode` and `decode`?**
`tokenize` returns the token strings (pieces); `encode` returns integer ids, usually with special tokens added; `decode` turns ids back into text.
For byte-level tokenizers, `decode(encode(text))` returns the original text exactly.

### Tricky

**T1. Can you fine-tune a pretrained model with a different tokenizer?**
No. The embedding rows are indexed by the original tokenizer's ids. You can add a few new tokens (and resize the embeddings), but a different tokenizer breaks the mapping.

**T2. The same prompt costs different amounts on two providers. Why?**
Different tokenizers produce different token counts for the same text, and prices per token differ. Always count with the model's own tokenizer.

**T3. Are "hello" and " hello" the same token?**
No. Byte-level BPE includes the leading space in the token, so they have different ids. Stray spaces in prompts (such as a trailing space) can change model behaviour.

**T4. Is "4 characters per token" a safe estimate?**
Only for typical English. Code, numbers and many other languages (Hindi was 5x worse with GPT-2's tokenizer) need far more tokens.

**T5. Why do LLMs often fail to reverse a word or count its letters?**
They see multi-letter tokens, not characters ("strawberry" → "str", "aw", "berry"), so letter-level tasks are indirect. Spelling it out first, or using code, helps.

### Scenario

**S1. Your app launches in Hindi and Tamil, and token costs are 4x what you estimated.**
Your estimate used English. Count tokens on real Hindi and Tamil text, compare models whose tokenizers handle these scripts efficiently (large multilingual vocabularies), and budget per language.

**S2. Some users get "context length exceeded" errors and others never do.**
Their inputs tokenize to many more tokens (long documents, code, other languages). Count tokens with the real tokenizer before calling the model, then truncate, summarize or chunk.

**S3. After fine-tuning, a chat model produces odd, run-on answers.**
The chat template or special tokens probably differ between training and inference (for example a missing end-of-turn token). Use `apply_chat_template` in both places and check the formatted text.

## 2. Attention from scratch

Notebook: [2-attention-from-scratch.ipynb](2-attention-from-scratch.ipynb)

### Must-know

**Q1. Explain self-attention, in 30 seconds.**
Each token's vector is projected into a query, a key and a value. Each query is compared with every key by a dot product, scaled by √d, and a softmax turns the scores into weights.
Each token's output is the weighted average of all the values. So every token gathers information from the tokens most relevant to it, all in parallel.

**Q2. Why scale by √d_k?**
Dot products of d-dimensional vectors with unit-variance entries have variance d. Large scores saturate the softmax into a near one-hot distribution with vanishing gradients.
Dividing by √d keeps the variance around 1 for any head size (section 4).

**Q3. What are Q, K and V, intuitively?**
The query is what a token is looking for, the key is what each token can be matched on, and the value is the content it passes along when selected.
All three are learned linear projections of the same input (in self-attention).

**Q4. Why multiple heads?**
Each head can learn a different relationship (syntax, coreference, nearby words) in its own lower-dimensional subspace. Their outputs are concatenated and projected,
at about the same cost as one full-size head.

**Q5. What does the causal mask do, and why is it needed?**
It blocks attention to future positions by setting those scores to −∞ before the softmax. Decoder models train on whole sequences at once, predicting every next token in parallel;
without the mask each position could simply look at the answer.

**Q6. Why do transformers need positional encodings? Compare sinusoidal, learned and RoPE.**
Attention is permutation-equivariant, so without positions word order is invisible (section 7). Sinusoidal encodings add fixed waves; learned embeddings add a trained vector per position but cap the length;
RoPE rotates queries and keys so scores depend on relative distance, which generalizes better and allows context extension. Most modern LLMs use RoPE.

**Q7. What's inside a transformer block?**
Pre-norm multi-head self-attention with a residual connection, then a pre-norm position-wise feed-forward network (expand 4x, GELU or SwiGLU, project back) with another residual.
Attention mixes information across tokens; the feed-forward layer processes each token and stores much of the knowledge.

**Q8. How many parameters does a transformer block have?**
About 12·d²: 4·d² for the Q, K, V and output projections and 8·d² for a 4x feed-forward layer, plus small bias and norm terms. GPT-2 small (d = 768, 12 blocks) has about 85M in blocks and 124M in total.

**Q9. BERT vs GPT vs T5?**
BERT is an encoder with bidirectional attention, pre-trained by masked language modelling; best for understanding and embeddings. GPT is a decoder with causal attention,
pre-trained by next-token prediction; best for generation. T5 is an encoder-decoder that frames every task as text-to-text, with cross-attention from decoder to encoder.

**Q10. What is cross-attention?**
Attention whose queries come from one sequence (the decoder) and keys and values from another (the encoder's output, or image features in multimodal models).
It lets the output side look up relevant parts of the input.

**Q11. What's the complexity of self-attention, and how is it reduced?**
O(n²·d) time and O(n²) memory for the score matrix, for n tokens. FlashAttention avoids storing the matrix (linear memory, faster, exact).
Sliding-window, sparse and linear attention, and grouped-query attention (for the KV cache) reduce costs further, some approximately.

**Q12. Why did decoder-only models win for LLMs?**
Next-token prediction needs no labels, so they train on any text at huge scale, and one model handles every task through prompting and generation.
Training is simple and efficient, and with enough scale they also understand text well enough to replace most encoder uses.

**Q13. What does the feed-forward network do if attention already mixes tokens?**
Attention is mostly a weighted averaging of values; the feed-forward layer adds per-token non-linear processing. It holds about two thirds of a block's parameters
and research suggests it stores much of the factual knowledge.

### Tricky

**T1. Why divide by √d and not by d?**
The dot product of d random unit-variance entries has variance d, so its standard deviation is √d. Dividing by √d brings it back to about 1; dividing by d would shrink scores too much and flatten the softmax.

**T2. Attention ignores word order. How does BERT know the order of words?**
Positional embeddings (learned, in BERT's case) are added to the token embeddings, so the same word at different positions has different vectors.

**T3. Does FlashAttention approximate attention?**
No. It computes exactly the same result, in blocks inside fast on-chip memory, without storing the full score matrix. The speed-up comes from less memory traffic.

**T4. Does 12-head attention cost 12 times more than single-head attention?**
No. The model width is split across the heads (768 = 12 × 64), so the total computation is about the same as one 768-wide head.

**T5. Can an encoder-only model like BERT generate text?**
Not naturally. It's trained to fill in masked words using context on both sides, with no left-to-right generation objective. Generation uses decoder or encoder-decoder models.

### Scenario

**S1. Doubling the context length made training 3–4x slower and it ran out of memory.**
Attention cost grows with the square of the length. Use a fused attention kernel (FlashAttention via `scaled_dot_product_attention`), activation checkpointing, a smaller batch with gradient accumulation, or sliding-window attention.

**S2. You need models for semantic search and for a chatbot. Which architectures?**
Search: an encoder-style embedding model (sentence-transformers) that turns texts into vectors (folder 09). Chatbot: a decoder-only instruct model. Using a chat model for embeddings is slower and usually worse.

**S3. A model breaks on inputs longer than it was trained on.**
Learned absolute position embeddings can't go past their maximum, and even RoPE degrades beyond the training length. Use a model trained for longer contexts, RoPE scaling methods (position interpolation, YaRN) with some fine-tuning, or retrieve shorter inputs.

## 3. Training a tiny GPT

Notebook: [3-training-a-tiny-gpt.ipynb](3-training-a-tiny-gpt.ipynb)

### Must-know

**Q1. How is a GPT trained, in 30 seconds?**
It's a decoder-only transformer trained on next-token prediction. Each training window is shifted by one token to make the targets; the causal mask lets every position predict its next token in one forward pass,
and the loss is the average cross-entropy. Optimization is AdamW with warm-up, cosine decay and gradient clipping, over huge amounts of unlabelled text.

**Q2. What are teacher forcing and exposure bias?**
During training the model is always given the true previous tokens (teacher forcing), which makes training parallel and stable. At generation time it conditions on its own outputs,
which it never saw in training, so early mistakes can push it off course (exposure bias).

**Q3. What is perplexity?**
The exponential of the average cross-entropy loss: roughly the number of equally likely tokens the model is choosing between. Lower is better. An untrained model has perplexity close to the vocabulary size.

**Q4. What loss do you expect at initialization, and why check it?**
About ln(vocabulary size), because a fresh model with small weights predicts roughly uniformly. A very different value points to a bug in the loss, the targets or the initialization (section 4).

**Q5. What is weight tying?**
Using the token-embedding matrix as the output layer's weights. Input and output both map between tokens and the same vector space, so sharing saves `vocabulary × d_model` parameters and often improves small models.

**Q6. Greedy vs temperature vs top-k vs top-p sampling?**
Greedy always picks the most likely token: deterministic but prone to loops. Temperature rescales the logits before sampling (lower is safer, higher more diverse).
Top-k samples from the k most likely tokens; top-p from the smallest set whose probabilities sum to p, adapting to the model's confidence.

**Q7. Why does greedy decoding repeat itself?**
Once a phrase appears, it becomes the most likely continuation of itself; always taking the argmax keeps choosing it, so the text falls into loops (section 7).
Sampling, repetition penalties or beam search with n-gram blocking reduce this.

**Q8. Why is generation slower than training, per token?**
Training processes all positions of a window in parallel. Generation is sequential: each new token needs a forward pass that depends on the previous one.
The KV cache avoids recomputing keys and values for earlier tokens, but each step still waits for the last (folder 07).

**Q9. How do you tell that a language model is overfitting, and why do large LLMs train for only about one epoch?**
Training loss keeps falling while validation loss flattens and rises (section 6). LLMs have so much data that one pass is affordable; repeating data leads to memorization and wastes compute
that could see new text.

**Q10. Why initialize weights with a small standard deviation like 0.02?**
Small weights keep the initial logits near zero (uniform predictions) and the activations in a stable range through the residual stream. GPT-2 additionally scales the residual output projections by 1/√(2 · layers)
so the sum over many blocks doesn't grow with depth.

**Q11. How much compute does training a transformer take?**
About 6 × N × D floating-point operations for N parameters and D training tokens (2 for the forward pass, 4 for the backward pass). Compute-optimal training (Chinchilla) uses about 20 tokens per parameter;
production models often train much longer to get a smaller, cheaper-to-serve model.

**Q12. What separates this tiny GPT from a production LLM?**
Scale (billions of parameters, trillions of tokens), data pipelines (filtering, deduplication, mixing), architecture updates (RoPE, RMSNorm, SwiGLU, grouped-query attention),
distributed bf16 training, long context, and post-training (supervised fine-tuning and RLHF or DPO) to make it follow instructions safely.

### Tricky

**T1. Lower training loss means a better language model, right?**
Not if validation loss has stopped improving: the model is memorizing the training text. Judge by validation loss, perplexity on held-out data, and task evaluations.

**T2. Greedy decoding always picks the most likely token. Is that the highest-quality text?**
No. Greedy decoding often falls into repetition loops, and the most likely token at each step doesn't give the most likely or best overall text. Sampling with temperature and top-p usually reads better.

**T3. Do all large models tie the input and output embeddings?**
No. Tying saves parameters and helps small models; many large models keep them separate for more flexibility, since the embedding is a small share of their parameters.

**T4. Why does generation without a KV cache get slower as the text grows?**
Each new token reruns the model over the whole sequence so far, so the work per token grows with the length. The KV cache stores earlier keys and values so each step only processes the new token.

### Scenario

**S1. Your small language model reproduces training passages word for word.**
It's memorizing: too many passes over too little data. Add more (deduplicated) data, stop at the best validation loss, add dropout, or use a smaller model.

**S2. You have the budget to train a 1B-parameter model. How many tokens should it see?**
At least about 20B (the Chinchilla rule of thumb, 20 tokens per parameter), and often much more if the model will serve heavy traffic, because a longer-trained small model is cheaper to run.

**S3. Your model's generations keep looping on the same sentence.**
Use sampling instead of greedy decoding (temperature 0.7–1.0 with top-p), add a repetition or frequency penalty, check for stop tokens, and consider that the model may be undertrained.
