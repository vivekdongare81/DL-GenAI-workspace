# 03 — Training Deep Networks: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Optimizers and learning-rate schedules](#1-optimizers-and-learning-rate-schedules)
- [2. Normalization, residual connections and regularization](#2-normalization-residual-connections-and-regularization)
- [3. Training at scale and debugging](#3-training-at-scale-and-debugging)

## 1. Optimizers and learning-rate schedules

Notebook: [1-optimizers-and-learning-rate-schedules.ipynb](1-optimizers-and-learning-rate-schedules.ipynb)

### Must-know

**Q1. Explain Adam, in 30 seconds.**
Adam keeps two running averages per weight: the gradient (momentum, β1 = 0.9) and the squared gradient (β2 = 0.999). It corrects both for starting at zero,
then updates each weight by `lr · m̂ / (√v̂ + ε)`. The momentum smooths the direction; dividing by `√v̂` gives each weight its own step size,
so every weight moves by roughly `lr` regardless of its gradient scale. It costs two extra numbers per weight.

**Q2. Why does momentum help?**
It averages gradients over recent steps. Directions that stay consistent build up speed, while zig-zags across a ravine cancel out,
so it is faster on badly scaled losses and carries the weights across flat regions and saddle points.

**Q3. SGD or Adam: when would you use each?**
Adam (or AdamW) converges fast with little tuning and is the default for transformers. SGD with momentum uses less memory and,
well tuned with a schedule, often generalizes slightly better on vision tasks. Adam is much less sensitive to the learning rate (section 6).

**Q4. What is bias correction in Adam?**
`m` and `v` start at zero, so for the first steps they are biased towards zero. Dividing by `1 − β1^t` and `1 − β2^t` removes that bias; the effect fades as t grows.

**Q5. What's the difference between Adam with weight decay and AdamW?**
Adam's `weight_decay` adds `λw` to the gradient (L2), which then gets divided by `√v`, so weights with large gradients are barely decayed.
AdamW applies the decay directly to the weights, separately from the adaptive step, so every weight decays at the same rate. AdamW is the standard for transformers.

**Q6. Why use a learning-rate schedule?**
A high learning rate makes fast progress early, but bounces around the minimum; lowering it later lets the model settle into a better point.
In section 8, decaying schedules ended about 1% more accurate than a constant learning rate.

**Q7. Why do transformers need warm-up?**
At the start the weights are random and Adam's variance estimate is based on very few gradients, so full-size updates can be destructive
and training can diverge. Warm-up raises the learning rate gradually over the first steps. It also makes large-batch training with a scaled learning rate stable.

**Q8. How do you choose a learning rate?**
Start from known defaults (1e-3 for Adam; around 3e-4 for transformers), run an LR range test, and search a few values on a log scale around it.
Tune the learning rate before anything else, and re-tune it when the batch size changes.

**Q9. How are batch size and learning rate related?**
Larger batches give less noisy gradients, so they can take larger steps. The linear scaling rule multiplies the learning rate by k when the batch grows by k (for SGD, with warm-up);
for Adam, √k is a common start. Past some batch size, returns diminish.

**Q10. How much memory does the optimizer use?**
SGD: none extra. Momentum: one number per weight. Adam/AdamW: two per weight, so for a 7B model 56 GB in float32 just for the optimizer state.
Fixes include sharding the state across GPUs (ZeRO, FSDP), 8-bit optimizers, Adafactor, and training only a few weights (LoRA).

**Q11. Why does AdaGrad stop learning?**
It divides by the square root of the *sum* of all past squared gradients. That sum only grows, so the effective learning rate shrinks towards zero. RMSProp and Adam use a running average instead.

**Q12. Are local minima a big problem in deep learning?**
Less than expected. In high dimensions, most points with zero gradient are saddle points rather than bad minima, and most minima found by SGD-type methods have similar loss.
Plateaus and saddle points slow training, and momentum and adaptive methods help get through them.

**Q13. The loss suddenly becomes NaN. What do you check on the optimizer side?**
A learning rate that is too high, a missing warm-up, exploding gradients (add gradient clipping, 03.3), float16 overflow (03.3), or ε being too small.
Lower the learning rate first; log the gradient norm to see where it blows up.

### Tricky

**T1. Adam adapts the step size per weight. Do you still need a learning-rate schedule?**
Yes. Adam rescales relative step sizes, but the global learning rate still sets how big all steps are. Decaying it (and warming it up for transformers) still improves the final result.

**T2. Is `Adam(weight_decay=0.01)` the same as `AdamW(weight_decay=0.01)`?**
No. Adam's version adds L2 to the gradient, which then gets divided by √v, so weights with large gradients are barely decayed. AdamW applies the decay directly and evenly.

**T3. You doubled the batch size. Should the learning rate change?**
Usually yes: larger batches give less noisy gradients and can take larger steps. Scale the learning rate (about linearly for SGD, about √2 for Adam), add warm-up, and re-check on validation.

**T4. Why might SGD with momentum generalize better than Adam?**
A common explanation is that SGD's noisier updates settle in flatter minima, which generalize better. It's observed mainly on vision tasks; for transformers, AdamW is the standard.

**T5. Warm-up made no difference on your model. Was it useless?**
For a small MLP, yes. It matters for transformers, very large learning rates and large batches, where the first full-size updates can wreck training.

### Scenario

**S1. The loss falls for a while, then suddenly spikes and never recovers.**
Likely a learning rate that is too high for the later phase, exploding gradients, or a bad batch. Add a decaying schedule and warm-up, clip gradients, log the gradient norm to find the spike, and check the data around that step.

**S2. Fine-tuning a pretrained transformer ruins it within the first steps.**
The learning rate is far too high for fine-tuning. Use something like 1e-5 to 5e-5 with AdamW and warm-up, or freeze most weights and use LoRA.

**S3. Training a large model runs out of memory exactly at the first optimizer step.**
Adam's state (two numbers per weight) is allocated on the first step. Use an 8-bit optimizer or Adafactor, shard the optimizer state (ZeRO, FSDP), or train only small adapters (LoRA).

## 2. Normalization, residual connections and regularization

Notebook: [2-normalization-residuals-and-regularization.ipynb](2-normalization-residuals-and-regularization.ipynb)

### Must-know

**Q1. Your model overfits. What do you do, in 30 seconds?**
Confirm it with learning curves (training improving, validation stalling). Then, roughly in order: get more data or use data augmentation;
add regularization (dropout, weight decay with AdamW, label smoothing); use early stopping on a validation set and keep the best checkpoint; and reduce the model size if needed.

**Q2. How does BatchNorm work, and what changes between training and eval?**
It normalizes each feature using the batch mean and variance, then applies a learned scale γ and shift β. During training it uses batch statistics
and updates running averages; in eval mode it uses the running averages, so predictions don't depend on the batch. Forgetting `model.eval()` is a classic bug.

**Q3. BatchNorm vs LayerNorm? Why do transformers use LayerNorm?**
BatchNorm normalizes each feature across the batch; LayerNorm normalizes across the features of each example. LayerNorm doesn't depend on batch size
or sequence length and behaves the same in training and inference, which suits variable-length sequences and small or uneven batches.

**Q4. What is RMSNorm, and why do LLMs use it?**
LayerNorm without the mean subtraction (and usually without the shift β): divide by the root mean square and scale. It's cheaper and works as well, so LLaMA-style models use it.

**Q5. Pre-norm vs post-norm?**
Post-norm (the original transformer) applies LayerNorm after adding the residual; pre-norm applies it to the input of each sub-layer, inside the residual branch.
Pre-norm keeps a clean residual path, so deep models train stably with less warm-up; nearly all modern LLMs use it.

**Q6. Why do residual connections help?**
The block learns a correction F(x) added to its input, so the identity is easy to learn. The derivative of `x + F(x)` includes 1, giving gradients a direct path
to early layers, which lets very deep networks train. They're paired with normalization so activations don't grow with depth (section 6).

**Q7. How does dropout work, and why scale by 1/(1 − p)?**
During training it zeroes each activation with probability p, so the network can't depend on specific neurons, like averaging many thinned networks.
Scaling the kept values by 1/(1 − p) keeps the expected activation the same, so no change is needed at inference, when dropout is turned off.

**Q8. Is weight decay the same as L2 regularization? Why not decay biases and norm parameters?**
For SGD they're the same. For Adam they differ, because the L2 gradient gets rescaled per weight; AdamW applies true weight decay.
Biases and normalization scales don't drive overfitting, and decaying norm scales towards zero hurts, so they're usually excluded.

**Q9. What causes vanishing and exploding gradients, and how are they fixed?**
Backprop multiplies one factor per layer, so long chains shrink or blow up gradients. Fixes: ReLU-type activations, He or Xavier initialization,
normalization layers, residual connections, gated units in RNNs, and gradient clipping for explosions (03.3).

**Q10. Why can't you train BatchNorm with a batch size of 1?**
The batch variance of one value is undefined, and very small batches give noisy statistics that hurt training. Use GroupNorm or LayerNorm, accumulate statistics, or use larger batches.

**Q11. What is label smoothing, and why use it?**
It replaces the one-hot target with 1 − ε for the true class and spreads ε over all classes. The model is no longer rewarded for pushing probabilities to exactly 1,
which reduces overconfidence, improves calibration and often accuracy slightly.

**Q12. Why does data augmentation work? What about text?**
It creates new, realistic training examples that keep the label, teaching the model which changes don't matter (a flipped shoe is still a shoe).
For text it's harder: back-translation, paraphrasing with an LLM, synonym replacement, or random token masking.

**Q13. Why is validation loss sometimes rising while validation accuracy stays flat?**
The model is becoming overconfident: the few examples it gets wrong are predicted with ever higher confidence, so the loss on them grows, while the argmax (accuracy) barely changes.
Regularization, label smoothing and early stopping on the validation loss all help (section 9).

**Q14. Where does dropout go in a transformer, and is it used in LLMs?**
After the attention weights, after each sub-layer before the residual add, and on the embeddings, usually at 0.1. Large LLM pre-training on huge datasets often uses no dropout
because a single pass over the data rarely overfits; fine-tuning on small data may add it back.

### Tricky

**T1. Does BatchNorm behave the same during training and inference?**
No. Training uses the current batch's statistics and updates running averages; inference (`eval()`) uses the running averages. Forgetting to switch is a classic bug.

**T2. Can residual connections alone make a 100-layer network trainable?**
Not reliably. Without normalization, each block adds to the signal and activations grow with depth; in the notebook, residual-only training blew up. Pair them with normalization (pre-norm).

**T3. Should you use dropout together with BatchNorm?**
Carefully. Dropout changes the variance BatchNorm sees between training and inference, which can hurt. Many CNNs drop dropout in favour of BatchNorm plus weight decay and augmentation.

**T4. Validation loss rises while validation accuracy stays flat. Is that overfitting?**
It's overconfidence: the model becomes more certain about the examples it gets wrong, so the loss grows while the argmax barely changes. Regularization, label smoothing and early stopping on validation loss help.

**T5. Why exclude LayerNorm and bias parameters from weight decay?**
They don't drive overfitting, and pulling normalization scales towards zero weakens the layer. Decay only weight matrices and embeddings.

### Scenario

**S1. Accuracy drops sharply when the model is served one request at a time.**
BatchNorm is running in training mode (computing statistics from a batch of one), or its running statistics don't match production data. Make sure `eval()` is set; for tiny batches, consider GroupNorm or LayerNorm.

**S2. Your 50-layer custom network won't train.**
Add residual connections with normalization, use He initialization, lower the learning rate with warm-up, and log gradient norms per layer to see where the signal dies.

**S3. With 5,000 examples, the model scores 99% on training and 80% on validation.**
Start from a pretrained model if one exists, add data augmentation, dropout, weight decay and early stopping, try a smaller model, and collect more data if possible.

## 3. Training at scale and debugging

Notebook: [3-training-at-scale-and-debugging.ipynb](3-training-at-scale-and-debugging.ipynb)

### Must-know

**Q1. Your model doesn't fit in GPU memory. What can you do, in 30 seconds?**
Cheapest first: mixed precision (bf16) halves activation memory; a smaller micro-batch with gradient accumulation keeps the same effective batch;
activation checkpointing trades compute for memory; 8-bit optimizers or Adafactor shrink the optimizer state; FSDP or ZeRO shard weights, gradients and optimizer state across GPUs;
for fine-tuning, LoRA or QLoRA trains only small adapters.

**Q2. What is gradient clipping, and when do you need it?**
It caps the total gradient norm at a threshold by rescaling all gradients, keeping their direction. It protects against rare huge gradients that destabilize training,
common in RNNs and transformers (max_norm = 1.0). Logging the pre-clip norm also shows when training is going wrong.

**Q3. How does mixed precision training work?**
Autocast runs matrix multiplies and convolutions in 16-bit floats and keeps numerically sensitive operations (softmax, norms, losses) in float32. Weights stay in float32,
so small updates aren't lost. It's faster on Tensor Cores and uses less activation memory.

**Q4. float16 vs bfloat16 for training? What is loss scaling?**
float16 has more precision but a small range: small gradients underflow to zero and large values overflow. Loss scaling multiplies the loss before backward so gradients stay representable,
then unscales them in float32; GradScaler adjusts the scale dynamically and skips steps with inf/NaN. bfloat16 has float32's range, so it needs no scaling and is preferred where supported.

**Q5. How does gradient accumulation work, and what are its limits?**
Run several micro-batches, divide each loss by their number, call backward on each without zeroing, then step once: the same gradient as one big batch.
It costs time, not memory. BatchNorm only sees micro-batch statistics, and the learning rate should match the effective batch size.

**Q6. What is activation checkpointing?**
Instead of saving every intermediate activation for backward, save only some (for example each block's input) and recompute the rest during the backward pass.
It cuts activation memory substantially for about one extra forward pass, around 20–30% more compute.

**Q7. How does DDP work?**
Each GPU runs a process with a full copy of the model. A DistributedSampler gives each a different shard of the data. After backward, DDP all-reduces (averages) the gradients across processes,
overlapping communication with computation, so every copy applies the same update and stays identical.

**Q8. DDP vs FSDP (or ZeRO)?**
DDP replicates everything on every GPU, which is fast but limited by one GPU's memory. FSDP and ZeRO shard parameters, gradients and optimizer state across GPUs and gather each layer's weights only when needed,
so much larger models fit, at the cost of more communication.

**Q9. What are tensor and pipeline parallelism?**
Tensor parallelism splits individual weight matrices across GPUs so one layer's matrix multiply runs on several GPUs at once. Pipeline parallelism puts different layers on different GPUs
and streams micro-batches through them. Very large LLMs combine both with data parallelism.

**Q10. Why call `sampler.set_epoch(epoch)` in distributed training?**
DistributedSampler seeds its shuffle with the seed plus the epoch. Without `set_epoch`, every epoch uses the same order. Setting it changes the order every epoch while keeping all processes consistent.

**Q11. Why track experiments, and with what?**
To compare runs reliably and reproduce the best one: parameters, metrics over time, code version and output files in one place. MLflow (self-hosted, model registry) or Weights & Biases (hosted dashboards).

**Q12. Your training loss isn't going down. How do you debug it?**
Check the data (look at examples and labels after the DataLoader), the loss at initialization (about ln(classes)), and whether the model can overfit one small batch.
Then check gradient norms, try learning rates 10x up and down, compare with a simple baseline, and verify `train()`, `eval()` and `zero_grad()`.

**Q13. The loss became NaN. What do you do?**
Find the first step where it happens; log the gradient norm and look for spikes. Common causes: a learning rate that is too high, missing warm-up, log of zero or division by zero in custom code,
float16 overflow, bad input values. Use anomaly detection to find the operation, add clipping, lower the learning rate, and use the built-in fused losses.

### Tricky

**T1. In mixed-precision training, are the weights stored in 16 bits?**
No. The master weights stay in float32 so small updates aren't lost; autocast runs the maths (matrix multiplies, convolutions) in 16 bits.

**T2. Does gradient accumulation give exactly the same result as a big batch?**
The gradients match for most layers, but BatchNorm only sees each micro-batch's statistics, and the number of optimizer steps per epoch changes, so the schedule must be adjusted.

**T3. Can DDP train a model that doesn't fit on one GPU?**
No. DDP keeps a full copy on every GPU. Use FSDP or ZeRO to shard the weights, gradients and optimizer state, or tensor and pipeline parallelism.

**T4. You clip gradients at 1.0. Does the learning rate still matter?**
Yes. Clipping only caps rare large gradients; the learning rate still sets the size of every normal step.

### Scenario

**S1. The loss becomes NaN only when you turn on float16.**
Float16 overflowed or small gradients underflowed. Use `GradScaler` for loss scaling, switch to bfloat16 if the hardware supports it, and keep custom numerically sensitive operations in float32.

**S2. Training on 8 GPUs is only 3x faster than on one.**
Look for communication overhead (small per-GPU batches, slow interconnect), data loading bottlenecks, synchronization points (`.item()` every step) and uneven work.
Check GPU utilization, increase the per-GPU batch, and make sure gradients sync while the backward pass runs.

**S3. A model that used to reach 90% reaches 85% after a refactor.**
Compare configs and data pipelines (augmentation, normalization, splits) between the two runs in your tracker, rerun the overfit-one-batch test, check `train()`/`eval()` and seeds, and bisect the commits.
