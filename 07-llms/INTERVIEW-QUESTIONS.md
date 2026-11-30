# 07 — LLMs: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in production, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. How LLMs are trained](#1-how-llms-are-trained)
- [2. LLM inference](#2-llm-inference)
- [3. Open models in practice](#3-open-models-in-practice)

## 1. How LLMs are trained

Notebook: [1-how-llms-are-trained.ipynb](1-how-llms-are-trained.ipynb)

### Must-know

**Q1. How is an LLM like ChatGPT or Claude trained, in 30 seconds?**
Pre-training on trillions of tokens with next-token prediction gives a base model with broad knowledge. Supervised fine-tuning on example conversations teaches it to follow instructions.
Preference tuning (RLHF or DPO) makes its answers more helpful and safe, and reinforcement learning on checkable problems teaches step-by-step reasoning.

**Q2. What are scaling laws, and what did Chinchilla show?**
Loss falls as a smooth power law in parameters, data and compute. Chinchilla showed that for a fixed compute budget, parameters and tokens should grow together, about 20 tokens per parameter,
so many earlier models were too large and undertrained.

**Q3. Why do modern models train on far more than 20 tokens per parameter?**
Chinchilla optimizes training cost only. A smaller model trained on more data reaches similar quality and is much cheaper and faster to run for millions of users, so the extra training pays off at inference.

**Q4. What is SFT, and why mask the prompt tokens?**
Supervised fine-tuning trains on (prompt, ideal answer) conversations with the next-token loss. The prompt tokens get label −100 so only the answer is learned:
the goal is to generate good responses, not to model user questions.

**Q5. Explain RLHF.**
Collect human comparisons between answers, train a reward model with the Bradley–Terry loss to score preferred answers higher, then optimize the LLM with PPO to maximize reward
minus a KL penalty that keeps it close to the SFT model and prevents reward hacking.

**Q6. What is DPO, and why is it popular?**
Direct Preference Optimization turns the RLHF objective into a simple loss on preference pairs: increase the chosen answer's log-probability relative to a frozen reference more than the rejected one's.
No reward model and no RL loop, so it's simpler, cheaper and more stable.

**Q7. What is reward hacking?**
The policy finds outputs that score high with the reward model without actually being better, such as overly long or flattering answers, because the reward model is an imperfect proxy.
KL penalties, better reward models and human checks reduce it.

**Q8. What makes reasoning models different?**
They're trained with reinforcement learning on verifiable tasks to produce a long chain of thought before the final answer, and their accuracy improves with more test-time computation.
They're stronger at maths, code and planning, but slower and more expensive per answer.

**Q9. What is a mixture of experts, and what are total vs active parameters?**
The feed-forward layer is replaced by many experts and a router that sends each token to the top-k of them. Total parameters (all experts) set the memory needed;
active parameters (the experts used per token) set the compute. A load-balancing loss keeps the experts evenly used.

**Q10. Base model vs instruct model?**
A base model only continues text in the style of its training data. An instruct model has been post-trained (SFT and preference tuning) to follow instructions in a chat format;
it's what applications use. Base models are the starting point for your own fine-tuning.

**Q11. Why does data deduplication matter in pre-training?**
Duplicated text is memorized and repeated, wastes compute, and can leak benchmark answers. Removing exact and near duplicates (MinHash) improves quality and makes evaluation honest.

**Q12. What is RLAIF or Constitutional AI?**
Using an AI model, guided by a written set of principles, to produce the preference labels or critiques instead of humans. It scales feedback cheaply; humans still check the results.
### Tricky

**T1. If DPO has no reward model, where does the preference signal come from, and why does it need a reference model?**
From the same preference pairs (chosen vs rejected answers). The frozen reference (the SFT model) anchors the loss: DPO rewards *raising* the chosen answer's probability relative to the reference,
which plays the role of RLHF's KL penalty and stops the model drifting into degenerate text.

**T2. Can SFT alone make a model helpful and safe? Why add preference tuning?**
SFT only imitates good examples; it never sees what a *bad* answer looks like, so it can't learn to avoid subtle failures. Preference tuning learns from comparisons,
which also captures qualities that are hard to write down but easy to judge (tone, helpfulness, refusing correctly).

**T3. A 47B-parameter MoE runs about as fast as a 13B dense model. Does it also fit in the memory of a 13B model?**
No. Compute per token follows the ~13B *active* parameters, but all ~47B must be loaded, because any token may be routed to any expert. MoE saves compute, not memory.

**T4. Why does RLHF need a KL penalty?**
Without it, the policy optimizes the reward model too hard and finds outputs that fool it (reward hacking: odd, overly long or flattering text), drifting far from fluent language.
The penalty keeps the model close to the SFT model.

**T5. Does chain-of-thought always improve answers?**
No. It helps multi-step maths, logic and code, but adds latency and cost, barely helps simple lookups, and the written reasoning can rationalize a wrong answer rather than reflect how the model got there.

**T6. Is a model trained on "Chinchilla-optimal" data always the best choice?**
Only if training cost is all that matters. For a product with heavy traffic, a smaller model trained far longer is usually better, because inference cost dominates over the model's lifetime.

### Scenario

**S1. Your company wants an LLM that knows its internal products and jargon. Pre-train, fine-tune, or RAG?**
Almost never pre-train. Use RAG for *knowledge* (facts change, need citations, and access control matters), and fine-tune only for *behaviour*: a format, tone or narrow task the prompt can't fix.
Often both: RAG for content, a light fine-tune or good prompts for style.

**S2. After fine-tuning on your support tickets, the model got worse at general questions. What happened, and what do you do?**
Catastrophic forgetting: training only on narrow data overwrote general abilities. Mix in general instruction data, lower the learning rate, train fewer epochs,
or use LoRA (folder 13) so the base weights stay frozen. Evaluate on both your task and a general benchmark before shipping.

**S3. After DPO, users say the answers became long-winded. Why?**
Preference data often favours longer answers (raters see "more" as "better"), so the model learns length as a shortcut. Balance lengths in the data, use length-controlled variants (e.g. SimPO),
add a length penalty, and track answer length in your evals.

**S4. Product asks whether to use a reasoning model for a customer-facing chatbot.**
Measure on your own tasks. Reasoning models cost more and take seconds longer, which hurts chat. Route instead: a fast standard model for simple questions,
a reasoning model for hard multi-step ones, and check the quality, latency and cost of each path.

## 2. LLM inference

Notebook: [2-llm-inference.ipynb](2-llm-inference.ipynb)

### Must-know

**Q1. What happens when an LLM generates an answer, in 30 seconds?**
The prompt is tokenized and processed in one parallel forward pass (prefill), which stores every token's keys and values in the KV cache and gives the first output token.
Then decode adds one token at a time: each step runs the model on the newest token only, reusing the cache, picks the next token with the decoding settings, and stops at an end token or the length limit.

**Q2. What is the KV cache, and why does it matter?**
The stored keys and values of all previous tokens, so each decode step doesn't recompute them; that made generation 3.6x faster in the notebook.
Its memory is 2 × layers × KV heads × head size × tokens × bytes, per sequence, and with many users and long contexts it fills more GPU memory than the weights.

**Q3. Prefill vs decode: what limits each?**
Prefill processes many tokens at once and is limited by compute; it sets the time to first token. Decode produces one token per pass, reading all the weights each time, so it's limited by memory bandwidth;
it sets tokens per second.

**Q4. What do temperature, top-k and top-p do? What would you use for JSON extraction?**
Temperature rescales the logits (low = more deterministic, high = more random); top-k keeps the k most likely tokens; top-p keeps the smallest set covering probability p.
For JSON extraction: temperature 0 (or close), plus structured output or a schema check.

**Q5. What is quantization, and how much memory does it save?**
Storing weights in fewer bits with a scale per block. Memory = parameters × bits ÷ 8: a 7B model is 14 GB in bf16, 7 GB in int8 and about 4 GB in 4-bit.
It also speeds up decoding, which is memory-bound. 8-bit is nearly lossless; 4-bit needs group scales or GPTQ/AWQ to keep quality.

**Q6. What is grouped-query attention?**
Several query heads share each key/value head, so the KV cache shrinks by the group factor (7x for Qwen2.5-0.5B) with little quality loss. LLaMA 3, Mistral and Qwen use it.

**Q7. Why do LLMs hallucinate?**
They're trained to produce plausible continuations, not to say "I don't know"; their knowledge is incomplete, compressed and has a cutoff date; and sampling can pick a wrong token that later tokens build on.

**Q8. How do you reduce hallucinations in a product?**
Ground the model: RAG with citations, tool calls for facts, instructions to abstain when the context lacks the answer, low temperature, validation of IDs and numbers against real data,
and an evaluation set that tracks the hallucination rate.

**Q9. What are TTFT and tokens per second, and what improves each?**
Time to first token depends on prefill: shorter prompts, prompt caching and faster hardware help. Tokens per second depends on decode: smaller or quantized models, speculative decoding
and better memory bandwidth help. Streaming makes the wait feel shorter.

**Q10. What are continuous batching and paged attention?**
Continuous batching adds and removes requests from the running batch at every decode step, so the GPU stays busy. Paged attention stores the KV cache in small fixed-size pages, like virtual memory,
so memory isn't wasted on reserved space. Both are core to vLLM's throughput.

**Q11. What is speculative decoding?**
A small, fast draft model proposes several tokens; the large model checks them all in one forward pass and keeps the ones it agrees with. The output is the same as the large model's alone, typically 2–3x faster.

### Tricky

**T1. You set temperature to 0, but the output still changes between calls. Why?**
Floating-point operations on GPUs aren't perfectly deterministic: the order of additions changes with batching, kernel choice and other users' requests, so near-ties between tokens can flip.
MoE routing and provider-side updates add more variation. Don't build features that rely on byte-identical outputs.

**T2. Does the KV cache speed up the first token?**
No. The cache is filled during prefill; it only speeds up the decode steps after that. Prompt (prefix) caching is what speeds up the first token, by reusing the cache of a repeated prompt.

**T3. Why are output tokens priced higher than input tokens?**
Input tokens are processed in parallel in one prefill pass. Output tokens are generated one at a time, each needing a full pass that reads all the weights, so they use far more GPU time per token.

**T4. Does a lower temperature stop hallucinations?**
No. It removes random unlikely picks, but if the model's most likely answer is wrong, greedy decoding states it confidently every time. Grounding (RAG, tools) addresses the knowledge gap.

**T5. Why does naive 4-bit quantization hurt so much more than 8-bit?**
4 bits give only 16 levels. One large weight (an outlier) sets the scale for its whole row, so most normal weights collapse onto a few levels. Group-wise scales, outlier handling
and calibration-based methods (GPTQ, AWQ) fix most of it; in the notebook, groups of 128 cut the damage by about two thirds.

**T6. A model supports a 128k context. Should you fill it?**
Not by default. Longer prompts cost more, slow the first token and grow the KV cache, and models often use information in the middle of long contexts poorly ("lost in the middle").
Retrieve the relevant parts instead.

**T7. Can you combine temperature 0 with top-p 0.9?**
You can set both, but temperature 0 means greedy decoding, so top-p has no effect. Many APIs recommend changing only one of temperature and top-p.

### Scenario

**S1. Your chatbot feels slow. How do you find and fix the cause?**
Measure TTFT and tokens per second separately. Slow TTFT: shorten the prompt, cache the fixed system prompt, retrieve less context. Slow tokens: use a smaller or quantized model,
speculative decoding, or a faster serving engine. Always stream the output so users see progress.

**S2. You must run a 7B model on a GPU with 16 GB of memory.**
In bf16 the weights alone take about 14 GB, leaving almost nothing for the KV cache. Use a 4-bit or 8-bit version (AWQ/GPTQ for vLLM, GGUF for llama.cpp), cap the context length,
and prefer a model with grouped-query attention.

**S3. Your self-hosted model runs out of GPU memory when many users are active.**
The KV cache grows with users × context length. Use a serving engine with paged attention and continuous batching (vLLM), set a maximum context and maximum concurrent requests,
quantize the KV cache, and choose GQA models. Add GPUs or replicas when the traffic justifies it.

**S4. Users report that the support bot invents order numbers and refund policies.**
Never let the model produce facts it can't see: fetch orders through a tool, put the policy text in the context (RAG), ask it to cite or say it doesn't know,
validate IDs and amounts against the database before showing them, and add these failing cases to an evaluation set that runs on every change.

## 3. Open models in practice

Notebook: [3-open-models-in-practice.ipynb](3-open-models-in-practice.ipynb)

### Must-know

**Q1. How do you choose an open model for a project, in 30 seconds?**
Start from the task (chat, code, embeddings, vision) and an instruct model. Shortlist families that fit the licence (commercial use?), languages and context length,
then pick the smallest size that fits the hardware and test it on your own examples, not just leaderboards. Move up a size only if the evaluation says so.

**Q2. How do you estimate whether a model fits on a machine?**
Weights = parameters × bits ÷ 8: a 7B model is 14 GB in 16-bit, 7 GB in 8-bit, about 4 GB in 4-bit. Add the KV cache (grows with context and users) and leave headroom,
roughly a third of the memory.

**Q3. Ollama vs llama.cpp vs vLLM?**
Ollama: the easiest way to run quantized (GGUF) models on a laptop. llama.cpp: the engine underneath, for CPUs, Macs and edge devices with full control.
vLLM: high-throughput GPU serving for many users, with continuous batching and paged attention. All expose an OpenAI-compatible API.

**Q4. What is an OpenAI-compatible API, and why does it matter?**
A de-facto standard HTTP format: `POST /v1/chat/completions` with a model name and a list of role/content messages, returning choices, a finish reason and token usage.
Because Ollama, vLLM, llama.cpp, LM Studio and many cloud providers speak it, one client can switch between them by changing the base URL.

**Q5. Why stream responses?**
Users see text after the first token instead of waiting for the full answer, so the app feels much faster (0.06 s vs about 1 s in the notebook) even though the total time is the same.
It also lets users stop a bad answer early.

**Q6. Why batch requests, and why left padding?**
Each decode step reads all the weights once; batching shares that read across many prompts, giving several times the throughput (3.1x for 8 prompts in the notebook).
Decoder models continue from the last position, so prompts must be padded on the left; right padding makes short prompts continue from padding tokens.

**Q7. What is safetensors, and why is it preferred?**
A file format that stores only raw tensors and their metadata, with no executable code, so loading it is safe (unlike pickle-based `.bin` files) and fast, using memory mapping.
It's the standard on the Hugging Face Hub.

### Tricky

**T1. You load a bf16 model with the default settings and it uses twice the memory you expected. Why?**
Many loaders default to float32, which upcasts the stored bf16 weights to 4 bytes each. Pass `dtype=torch.bfloat16` (or `"auto"`) to keep the stored precision.

**T2. Your batched generation gives good answers for the longest prompt but garbage for the short ones. What's wrong?**
Right padding. The short prompts end in padding tokens, and the decoder continues from there. Set `tokenizer.padding_side = "left"` for generation (right padding is fine for training and classification).

**T3. A model scores well on a public leaderboard but poorly on your task. How can that be?**
Leaderboards measure general benchmarks that may not match your domain, language or format, and some models are tuned to (or contaminated with) benchmark data.
Always build a small evaluation set from your own examples.

**T4. Is "open source" the same as "open weights"?**
No. Open weights means you can download and run the trained model, often under a custom licence with usage limits. Fully open source would also include the training data and code,
which few large models release. Always read the licence.

**T5. Does a 4-bit GGUF model on a laptop behave exactly like the original model on a server?**
Close, but not identical: quantization slightly changes the outputs, small models suffer more, and the chat template and default sampling settings in local tools may differ.
Re-run your evaluation on the exact deployment format.

### Scenario

**S1. Your team wants to prototype locally, then serve 500 internal users. What stack do you suggest?**
Prototype with Ollama on laptops against its OpenAI-compatible API. For production, serve the same model with vLLM on GPU servers behind the same API format, so the application code doesn't change.
Add authentication, rate limits, monitoring and an evaluation suite before rollout.

**S2. Legal says customer data must not leave your servers, but the team likes a hosted API model. What are the options?**
Self-host an open-weight model (vLLM on your GPUs), use a provider's deployment inside your cloud account or region with a no-retention agreement, or keep sensitive fields out of prompts (masking).
Compare quality on your evaluation set before committing.

**S3. The demo on your laptop is fast, but the GPU server is slow when 50 people use it.**
Check whether the server batches requests (a plain transformers loop doesn't; vLLM does, with continuous batching), whether the KV cache is running out of memory,
and whether prompts got longer. Measure time to first token and tokens per second separately, and add replicas only after fixing batching.

