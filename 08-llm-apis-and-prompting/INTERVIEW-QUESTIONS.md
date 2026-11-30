# 08 — LLM APIs and Prompting: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in production, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Calling LLMs behind an adapter](#1-calling-llms-behind-an-adapter)

## 1. Calling LLMs behind an adapter

Notebook: [1-calling-llms-behind-an-adapter.ipynb](1-calling-llms-behind-an-adapter.ipynb)

### Must-know

**Q1. Walk me through an LLM API call, in 30 seconds.**
You send a model name, a system prompt, the conversation as a list of user/assistant messages, `max_tokens` and decoding settings. You get back the text, a stop reason
(finished, hit the length limit, or wants a tool) and token usage, which is what you pay for. The API is stateless: you resend the history every time.

**Q2. Why wrap LLM calls in your own adapter or interface?**
So application code doesn't depend on one provider: you can switch models through configuration, test with a fake provider, and put retries, timeouts, fallbacks, logging and cost tracking in one place.

**Q3. Which errors should you retry, and how?**
Retry transient errors: rate limits (429), overloaded or server errors (5xx), timeouts and dropped connections, using exponential backoff with jitter and a maximum number of attempts.
Don't retry bad requests, authentication failures or prompts that are too long.

**Q4. How do you estimate the cost of an LLM feature?**
Count realistic input tokens (system prompt, history, retrieved documents) and output tokens with the model's tokenizer, multiply by the per-million prices for input and output,
then by requests per day. Output tokens are priced higher, and long contexts dominate input cost.

**Q5. How do you test code that calls an LLM?**
Unit tests use a fake provider with scripted answers and failures: fast, free and deterministic. Separately, an evaluation set checks answer quality against the real model (folder 12).

**Q6. Why stream, and how does it reach a web browser?**
Users see text after the first token, so the app feels fast. The backend reads the provider's stream and forwards the pieces to the browser, usually with server-sent events (SSE) or WebSockets.

**Q7. What do you log for each LLM call?**
Request id, provider, model, input and output tokens, latency, cost, stop reason and outcome (ok or error). Full prompts and answers only where privacy rules allow, with masking.

**Q8. Where should API keys live?**
In environment variables or a secrets manager, injected at runtime, never in code or git. Rotate them, use separate keys per environment, and keep `.env` in `.gitignore`.

### Tricky

**T1. The provider's SDK already retries. Do you still need your own retry logic?**
Often yes, but don't stack them blindly: two retry layers multiply the attempts and the wait. Decide one overall policy (attempts, total timeout, fallback) and configure the SDK's built-in retries to fit it.

**T2. Why add random jitter to backoff?**
Without it, many clients that failed at the same moment retry at exactly the same moments too, creating new spikes (a "thundering herd"). Jitter spreads the retries out.

**T3. Your answers are sometimes cut off mid-sentence. What's the first thing to check?**
The stop reason. If it's `max_tokens` (or `length`), the answer hit the limit: raise `max_tokens`, ask for shorter answers, or continue the generation. Always check the stop reason before using an answer.

**T4. Is falling back to another model always safe?**
No. A different model can answer in a different format, follow instructions differently or be weaker, so downstream parsing may break. Run the fallback model against the same evaluation set,
and make the fallback visible in logs and metrics.

**T5. Do LLM APIs remember previous messages?**
No, the chat APIs are stateless: memory is whatever history you send. Long conversations therefore get more expensive every turn, which is why apps trim, summarize or cache history.

### Scenario

**S1. Your provider has an outage during peak hours. What should already be in place?**
Timeouts and retries with backoff, a fallback provider or model that has been evaluated, graceful degradation in the product (a clear message, a queue for non-urgent jobs),
alerts on error rate and latency, and dashboards showing which provider served each request.

**S2. The monthly LLM bill doubled. How do you investigate?**
Use the per-call logs to break cost down by feature, model and user. Look for longer prompts (more history or documents), longer answers, retry storms, a switch to a bigger model,
or abuse. Then fix the biggest item: route to smaller models, trim context, cap `max_tokens`, cache the system prompt, add per-user limits.

**S3. You need to switch from one provider to another in two weeks. How do you make it safe?**
With an adapter, it's mostly a new provider class plus configuration. Run both on your evaluation set, compare quality, latency and cost, adjust prompts where the new model differs,
then roll out gradually (a percentage of traffic) while watching metrics, with the old provider as the fallback.
