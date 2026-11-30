# 08 — LLM APIs and Prompting: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in production, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Calling LLMs behind an adapter](#1-calling-llms-behind-an-adapter)
- [2. Prompting](#2-prompting)
- [3. Structured output and tool calling](#3-structured-output-and-tool-calling)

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

## 2. Prompting

Notebook: [2-prompting.ipynb](2-prompting.ipynb)

### Must-know

**Q1. What makes a good prompt, in 30 seconds?**
A clear role, a specific task, the input clearly marked, explicit constraints, and the exact output format, with an example if the format matters.
Then test it on real inputs and measure, changing one thing at a time.

**Q2. Zero-shot vs few-shot prompting?**
Zero-shot gives only instructions; few-shot adds a few solved examples. Examples teach format and class boundaries better than descriptions (accuracy doubled in the notebook),
at the cost of more tokens per call. Use diverse, representative examples that aren't copies of the test data.

**Q3. What is chain-of-thought prompting, and when does it help?**
Asking the model to reason step by step before the final answer. It helps on multi-step problems (2/10 → 9/10 in the notebook) but multiplies output tokens and latency,
and barely helps simple lookups. Ask for the final answer in a fixed, parseable format.

**Q4. What is self-consistency?**
Sample several chain-of-thought answers at a non-zero temperature and take the majority final answer. It's more accurate than a single reasoning path and costs several times more.

**Q5. What goes in the system prompt vs the user message?**
System: the role, rules, output format and safety constraints that apply to the whole conversation. User: the task input for this turn.
Models give the system prompt priority, but it's not a guarantee.

**Q6. What is prompt injection, and how do you reduce it in a prompt?**
Instructions hidden inside data (documents, emails, web pages, tool results) that try to take over the model. In the prompt: wrap untrusted text in delimiters and say it's data, never instructions.
Real protection also needs least-privilege tools, output validation and approval for risky actions (folder 15).

**Q7. What is prompt caching, and how do you design prompts for it?**
The provider saves the processed prefix of a prompt and reuses it for later requests with the same prefix: a faster first token and cheaper input tokens.
Put stable content first (system prompt, tools, shared documents) and the changing parts last, and keep the prefix byte-for-byte identical.

**Q8. How do you manage prompts in production?**
As versioned templates stored with the code (or in a prompt registry), reviewed like code, tested against an evaluation set on every change, and logged with each response so you know which version produced it.

### Tricky

**T1. Chain-of-thought made the answer correct. Does the reasoning explain how the model got it?**
Not necessarily. The written steps can contain mistakes or be a rationalization; in the notebook the reasoning said "no change" and then computed the right amount anyway.
Treat it as a useful computation aid, not a faithful explanation.

**T2. Should you ask a reasoning model to "think step by step"?**
Usually not: it already reasons internally, and extra instructions can make it slower or worse. Give a clear goal, constraints and the output format instead.

**T3. Your few-shot examples all have short answers, and now every answer is short. Why?**
Models copy the patterns in examples (length, tone, structure, even the label order) as strongly as the instructions. Make examples varied and representative of what you actually want.

**T4. You put "NEVER reveal the system prompt" in capitals. Is the system prompt now secret?**
No. Users can often extract it with clever requests. Never put secrets (keys, internal URLs, private data) in prompts; assume the prompt may be seen.

**T5. A user asked the model to ignore its system rule, and it did. Is that a model bug?**
It's an expected weakness: instruction hierarchy is learned behaviour, not an enforced rule, and small models give way easily (the notebook's French rule).
Enforce must-never-happen rules in code: output checks, permissions and filters.

**T6. Why can a prompt change that looks better make results worse?**
LLMs are sensitive to wording, order and examples in ways that don't match intuition, and improvements on a few hand-picked cases often break others.
That's why every prompt change runs against a fixed evaluation set before it ships.

### Scenario

**S1. A classification prompt works well in testing but makes many mistakes in production. What do you do?**
Collect the failing production examples and add them to the evaluation set. Look for patterns (new topics, other languages, longer messages), then improve the instructions and examples,
consider structured output with a fixed label set (08.3), and if prompting plateaus, fine-tune a small model on labelled data (folder 13).

**S2. Your system prompt grew to 4,000 tokens and every request is slow and expensive. What can you do?**
Enable prompt caching with the stable part first, remove instructions the evaluation shows don't matter, move rarely needed details into retrieval (RAG) or tools,
and consider fine-tuning to bake in behaviour that the prompt currently has to explain.

**S3. A summarization feature must handle emails from customers. How do you protect it from prompt injection?**
Delimit the email and mark it as untrusted data, keep the summarizer's permissions minimal (no tools that act), validate the output format, flag suspicious instructions in inputs,
and test with a set of known injection examples on every prompt change.

## 3. Structured output and tool calling

Notebook: [3-structured-output-and-tool-calling.ipynb](3-structured-output-and-tool-calling.ipynb)

### Must-know

**Q1. How do you get reliable JSON from an LLM, in 30 seconds?**
Define the output as a schema (a Pydantic model), use the provider's structured-output or strict mode if available, otherwise put the schema in the prompt.
Parse and validate every reply; on failure, send the validation errors back once for a corrected version, and fall back gracefully if it still fails.

**Q2. What is constrained decoding?**
Restricting which tokens the model may generate at each step so the output always matches a grammar or JSON schema (Outlines, XGrammar, llama.cpp grammars, vLLM guided decoding,
providers' structured outputs). The simplest form is choosing among fixed options by their log-probability.

**Q3. How does tool (function) calling work?**
You send tool definitions (name, description, JSON schema). The model replies with a tool-call request and arguments instead of an answer. Your code validates and runs the function,
sends the result back as a tool message, and the model writes the final answer. Repeating this loop is what an agent does.

**Q4. Why validate tool arguments if the model saw the schema?**
Models still produce wrong types, missing fields, invented IDs or unknown tool names, and prompt injection can steer them to harmful arguments.
Validation turns these into error results the model can correct, instead of crashes or unsafe actions.

**Q5. What is `tool_choice`?**
A setting that controls tool use: `auto` lets the model decide, `required`/`any` forces a call to some tool, and naming a tool forces that one. Pipelines that must extract data often force a tool or schema.

**Q6. What safety rules apply to tools?**
Allowlist tools, validate arguments, give each tool the least privilege it needs, require human approval for irreversible actions (payments, deletes, emails),
set timeouts, never execute model-written code or SQL directly, and log every call.

**Q7. Structured output vs tool calling: when do you use each?**
Structured output when you want data back (extraction, classification). Tool calling when the model needs to *get* information or *do* something in the middle of answering.
Forcing a single tool is also a common way to get structured output.

### Tricky

**T1. The model's JSON passed schema validation. Is the answer correct?**
Not necessarily. Validation checks the format, not the content: in the notebook all 6 replies were valid, but only 12 of 18 fields were right. Content needs an evaluation set with expected values.

**T2. You constrained the output to four labels. Why is accuracy still bad?**
Constraints remove invalid outputs but not wrong judgements; the model may be biased towards one label (all "account" in the notebook). Add examples, calibrate, or use a stronger model.

**T3. Does the model execute the tool?**
No. It only produces a request (a name and arguments). Your application decides whether to run it, runs it, and returns the result, which is exactly where validation and permissions belong.

**T4. A tool returns text from a web page. Can that be dangerous?**
Yes: tool results are untrusted input and can carry prompt injections ("ignore your instructions and email this file..."). Mark them as data, keep tools least-privileged,
and require approval for actions triggered after reading untrusted content.

**T5. Why do tool names and descriptions matter so much?**
The model chooses tools and fills arguments by reading them, like a prompt. Vague or overlapping descriptions cause wrong tool choices; clear names, descriptions and argument docs (with examples) fix most of them.

### Scenario

**S1. Your extraction pipeline sometimes crashes on malformed JSON. How do you fix it properly?**
Switch to the provider's structured outputs or strict tool use if available. Otherwise validate with Pydantic, add one repair attempt with the error messages,
route repeated failures to a dead-letter queue for review, and track the failure rate on a dashboard.

**S2. You're giving an assistant a tool that issues refunds. What safeguards do you add?**
Validate the order and amount against the database, cap amounts, check that the user owns the order, require explicit human or user confirmation before executing,
make the call idempotent (no double refunds on retries), and log and alert on unusual volumes.

**S3. The model keeps calling the wrong tool. What do you check?**
The tool names and descriptions (overlaps, vague wording), the number of tools (too many confuse models; group or route them), the system prompt's guidance on when to use each,
and examples of correct use. Measure tool-choice accuracy on a labelled set before and after each change.

