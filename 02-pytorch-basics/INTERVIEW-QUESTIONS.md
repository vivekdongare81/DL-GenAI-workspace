# 02 — PyTorch Basics: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Tensors and autograd](#1-tensors-and-autograd)
- [2. Modules, data and the training loop](#2-modules-data-and-the-training-loop)
- [3. From notebook to training script](#3-from-notebook-to-training-script)

## 1. Tensors and autograd

Notebook: [1-tensors-and-autograd.ipynb](1-tensors-and-autograd.ipynb)

### Must-know

**Q1. What is a tensor, and how does PyTorch's autograd work, in 30 seconds?**
A tensor is an n-dimensional array, like a NumPy array, that can also run on a GPU and record the operations applied to it.
When a tensor has `requires_grad=True`, PyTorch builds a computation graph during the forward pass. `loss.backward()` walks that graph in reverse,
applies the chain rule at each operation, and adds the gradient of the loss to each leaf tensor's `.grad`. The optimizer then uses those gradients to update the weights.

**Q2. How is a PyTorch tensor different from a NumPy array?**
Three things: it can live on a GPU (`.to("cuda")`), it can track gradients, and its default float type is float32 instead of float64.
The APIs are close (`dim` instead of `axis`). `torch.from_numpy` and `.numpy()` share memory on the CPU without copying; `torch.tensor` copies.

**Q3. What is a computation graph? Dynamic vs static graphs?**
A graph whose nodes are operations and whose edges are tensors, recorded so the backward pass can apply the chain rule.
PyTorch builds it while the code runs (dynamic, define-by-run): Python control flow works and debugging is ordinary Python debugging.
Static graphs (TensorFlow 1) are defined first and then run, which allows more optimization. `torch.compile` gives PyTorch much of that speed while keeping the eager style.

**Q4. Why do we call `optimizer.zero_grad()`? Why does PyTorch add gradients up instead of replacing them?**
`backward()` adds to `.grad`, so without clearing, each step would use the sum of all previous gradients. It adds up on purpose,
to support gradient accumulation: several small batches' gradients are summed before one optimizer step, simulating a larger batch.
It also lets one parameter receive gradient from several parts of the graph.

**Q5. `no_grad` vs `inference_mode` vs `detach()` vs `requires_grad=False`?**
`no_grad` and `inference_mode` are contexts in which nothing is recorded; `inference_mode` is slightly faster, but its outputs can never be used with autograd later.
`detach()` cuts one tensor out of the graph (same memory). `requires_grad_(False)` on parameters freezes them, as in transfer learning or fine-tuning only some layers.

**Q6. `view` vs `reshape`? What does contiguous mean?**
A tensor is memory plus a shape and strides. Contiguous means its elements are stored in the order its shape implies.
`view` only changes the shape metadata and fails if the memory layout doesn't allow it (for example after a transpose); `reshape` falls back to copying.
`transpose` and `permute` just swap strides, so they are free but make the tensor non-contiguous.

**Q7. float32 vs float16 vs bfloat16? Why do LLMs use bfloat16?**
float16 and bfloat16 both use 2 bytes, half of float32. float16 has more precision but a maximum of 65,504, so values overflow and training needs loss scaling.
bfloat16 has the same exponent range as float32 with fewer digits, so it rarely overflows and needs no loss scaling. Training cares more about range than precision,
so bfloat16 mixed precision is the default on modern GPUs.

**Q8. How much memory does a 7B-parameter model need?**
Weights alone: 7B × bytes per parameter, so 28 GB in float32, 14 GB in bfloat16, 7 GB in int8 and about 3.5 GB in 4-bit.
Full training needs much more: with Adam in mixed precision, about 16 bytes per parameter for weights, gradients and optimizer state (about 112 GB), plus activations.
That is why fine-tuning large models uses LoRA or QLoRA (folder 13).

**Q9. Why must GPU code be timed with `synchronize()`? Why can the GPU be slower than the CPU?**
GPU operations are asynchronous: the Python call returns as soon as the work is queued, so a timer without synchronization measures almost nothing.
For small operations, the fixed cost of launching GPU work and copying data outweighs the faster maths, so the GPU only wins on large matrices and batches.

**Q10. What is reverse-mode automatic differentiation, and why do neural networks use it?**
Reverse mode computes vector-Jacobian products by going backwards from the output. One backward pass gives the gradient of one scalar output with respect to all inputs.
Training has one scalar (the loss) and millions of inputs (the weights), so reverse mode costs about one extra forward pass, whereas forward mode would need one pass per weight.

**Q11. What causes "one of the variables needed for gradient computation has been modified by an inplace operation"?**
An in-place operation (`x.mul_()`, `x += 1`, `relu(inplace=True)`) overwrote a tensor that autograd had saved for the backward pass.
PyTorch tracks a version counter on each tensor and detects the change. The fix is the out-of-place version of the operation.

**Q12. What does `torch.gather` do? Give a use.**
It picks values along a dimension using an index tensor, for example one value per row. In classification it picks the log-probability of the true class
in each row, which is cross-entropy. In LLM training it picks the log-probability of each actual next token, which DPO and RLHF losses are built from.

**Q13. Give an example of a silent broadcasting bug.**
Predictions of shape (n, 1) minus targets of shape (n,) broadcast to an (n, n) matrix, so an MSE computed by hand is wrong with no error.
Guard with `assert pred.shape == target.shape`, or squeeze the prediction.

**Q14. When would you write a custom `torch.autograd.Function`?**
When an operation needs a gradient autograd can't produce or produces badly: the straight-through estimator for rounding in quantization-aware training,
a numerically stabler or memory-saving backward pass, or a custom GPU kernel. Verify it with `torch.autograd.gradcheck` in float64.

**Q15. How do you make a PyTorch training run reproducible?**
Seed Python's `random`, NumPy and PyTorch at the start, give the DataLoader a seeded generator, and on GPUs set `torch.use_deterministic_algorithms(True)`.
Also log library versions and the config. Even then, results can differ across GPU models and library versions.

### Tricky

**T1. `loss.backward()` works, but `y.backward()` on a vector output fails. Why?**
`backward()` without arguments needs a single number. For a vector it needs the vector `v` for the vector-Jacobian product (`y.backward(v)`), or reduce it first (`y.sum().backward()`).

**T2. You changed a NumPy array and the tensor you made from it changed too. Why?**
`torch.from_numpy` (and `.numpy()`) share memory with the array on the CPU. Use `torch.tensor(array)` or `.clone()` when you need an independent copy.

**T3. After `x.T`, `x.T.view(-1)` raises an error but `x.T.reshape(-1)` works. Why?**
The transpose only swaps strides, so its elements aren't contiguous in memory. `view` never copies and refuses; `reshape` makes a copy when needed (or call `.contiguous()` first).

**T4. Is `model.eval()` enough to make inference fast and memory-efficient?**
No. `eval()` only changes dropout and BatchNorm. Gradient tracking stays on until you also use `torch.inference_mode()` (or `no_grad()`).

**T5. Why can `losses.append(loss)` cause a memory leak?**
Each loss tensor keeps a reference to its whole computation graph, so nothing is freed. Append `loss.item()` (or `loss.detach()`) instead.

### Scenario

**S1. Training gets slower and memory keeps growing every step.**
Something is holding on to computation graphs: storing loss tensors, accumulating `total_loss += loss` without `.item()`, or keeping outputs for logging.
Use `.item()` / `.detach()`, and check `torch.cuda.memory_allocated()` (or the MPS equivalent) over steps.

**S2. The code works on the CPU but fails on the GPU with a device error.**
Some tensor stays on the CPU: a tensor created inside `forward` (use `device=x.device` or a registered buffer), a batch not moved with `.to(device)`, or a mask or constant made outside the model.

**S3. A hand-written MSE gives a suspiciously wrong value and the model barely improves.**
A broadcasting bug: predictions of shape (n, 1) minus targets of shape (n,) give an (n, n) matrix. Assert `pred.shape == target.shape` before computing losses and metrics.

## 2. Modules, data and the training loop

Notebook: [2-modules-data-and-training-loop.ipynb](2-modules-data-and-training-loop.ipynb)

### Must-know

**Q1. Walk me through a PyTorch training loop, in 30 seconds.**
A Dataset returns single examples and a DataLoader batches and shuffles them. For each batch: move it to the device, `zero_grad()`, forward pass,
compute the loss, `backward()`, `optimizer.step()`. After each epoch, evaluate with `model.eval()` and `inference_mode()`, and save a checkpoint when validation improves.

**Q2. Why call `model(x)` instead of `model.forward(x)`?**
`__call__` runs registered hooks around `forward`. Calling `forward` directly skips them, which silently breaks tools that rely on hooks.

**Q3. What's the difference between a parameter and a buffer?**
Both are saved in the `state_dict` and moved by `.to(device)`. Parameters get gradients and are updated by the optimizer; buffers don't.
Examples of buffers: BatchNorm running statistics, attention masks, normalization constants.

**Q4. Why is a plain Python list of layers a bug? `nn.Sequential` vs `nn.ModuleList`?**
PyTorch only registers modules stored directly as attributes or inside its own containers, so layers in a list are not trained, moved or saved.
`Sequential` runs its layers in order; `ModuleList` just holds them and you write the loop in `forward`.

**Q5. What do `model.train()` and `model.eval()` change?**
They switch dropout (on or off) and BatchNorm (batch statistics or running averages). They don't affect gradient tracking; for that use `torch.inference_mode()` or `torch.no_grad()`.

**Q6. Dataset vs DataLoader? Map-style vs iterable datasets?**
A Dataset returns one example; a DataLoader batches, shuffles and loads in parallel. A map-style dataset has `__len__` and `__getitem__` (random access);
an IterableDataset yields examples in sequence, for streams too big to index.

**Q7. How do you batch sequences of different lengths?**
A custom `collate_fn` pads them to the longest in the batch and returns an attention mask so the model ignores the padding.
Grouping similar lengths together (bucketing) reduces wasted padding.

**Q8. What do `num_workers` and `pin_memory` do?**
`num_workers` loads batches in background processes so the GPU doesn't wait for data. `pin_memory` puts batches in page-locked memory
for faster, asynchronous copies to an NVIDIA GPU (used with `.to(device, non_blocking=True)`).

**Q9. Why do `CrossEntropyLoss` and `BCEWithLogitsLoss` take logits instead of probabilities?**
They combine softmax or sigmoid with the log in one numerically stable formula. Computing probabilities first can round to exactly 0 or 1,
which gives infinite or capped losses and zero gradients.

**Q10. What is `ignore_index=-100` for?**
Targets marked −100 are skipped in the loss. LLM training uses it for padding, and to skip the prompt tokens so the model only learns from the answer.

**Q11. What must a checkpoint contain to resume training exactly?**
The model `state_dict`, the optimizer `state_dict` (Adam's running averages), the learning-rate scheduler state, the epoch or step, and the random number generator states.
Restoring only the weights restarts the optimizer from zero and changes the run.

**Q12. `state_dict` vs `torch.save(model)`? Why `weights_only=True` or safetensors?**
`torch.save(model)` pickles a reference to the class, which breaks when code is moved. Pickle files can also run arbitrary code when loaded.
`weights_only=True` loads only tensors and basic types; safetensors contains only raw tensors, so it is safe and fast.

**Q13. Why weight the loss by batch size when averaging over an epoch?**
The last batch is usually smaller. A plain mean of batch losses would give its examples more weight than the others.

**Q14. Why can training on a GPU be slower than on the CPU?**
Each GPU operation has a fixed launch cost and data must be copied over. With a tiny model or batch, that overhead is bigger than the time saved on the maths.

**Q15. Training is slow. How do you find out whether data loading is the bottleneck?**
Time one pass over the DataLoader without training and compare it with a full epoch, or watch GPU utilization. If loading is a large share,
add `num_workers`, use `pin_memory`, move preprocessing out of `__getitem__`, or store the data in a faster format.

### Tricky

**T1. Your model's layers are in a plain Python list and training runs without errors. What's wrong?**
Those layers aren't registered: they don't appear in `parameters()`, so they're never trained, moved to the GPU or saved. Use `nn.ModuleList`.

**T2. Validation accuracy changes every time you evaluate the same weights. Why?**
The model is still in training mode, so dropout is active (and BatchNorm uses batch statistics). Call `model.eval()` before evaluating.

**T3. A DataLoader with `num_workers=4` crashes in a Jupyter notebook on macOS. Why?**
Workers start new Python processes that must import the Dataset class; a class defined inside a notebook can't be imported. Move the Dataset into a module (and use the main guard in scripts).

**T4. You resumed from a checkpoint and the run diverged from the original. What was missing?**
Probably the optimizer state (Adam's running averages), the learning-rate scheduler, and the random states for dropout and shuffling. Restoring only the weights changes the run.

**T5. Why can sigmoid + `BCELoss` train worse even when the loss values look reasonable?**
For confidently wrong examples, the sigmoid rounds to exactly 0 or 1, so the gradient becomes zero and the model can't learn from its worst mistakes. `BCEWithLogitsLoss` stays stable.

### Scenario

**S1. GPU utilization is only about 30% during training.**
The GPU is waiting for data. Time a loading-only pass, then add `num_workers`, use `pin_memory`, move heavy preprocessing offline, store data in a faster format, or use a larger batch.

**S2. A model trained on a GPU must be served on CPU-only machines.**
Save the `state_dict` (or safetensors), load with `map_location="cpu"`, call `eval()` and use `inference_mode()`, and keep preprocessing (normalization) inside the model or a shared function.
Consider exporting to ONNX for faster CPU inference.

**S3. A checkpoint from last month won't load after a code refactor.**
If the whole model was pickled, the class path changed: load the `state_dict` instead. If parameter names changed, remap the keys. Store the config with every checkpoint so the model can be rebuilt.

## 3. From notebook to training script

Notebook: [3-from-notebook-to-training-script.ipynb](3-from-notebook-to-training-script.ipynb)

### Must-know

**Q1. How do you turn notebook code into production training code, in 30 seconds?**
Move the data, model and training code into modules; put every setting in a config file validated with Pydantic, with command-line overrides;
log to the console and a file; seed everything and save the config and git commit with each run; save a best checkpoint and a resumable last checkpoint;
add early stopping; and write tests, including an overfit-one-batch test, that run in CI.

**Q2. Why validate the config?**
So mistakes fail immediately instead of after hours of training. Pydantic checks types and ranges, and `extra="forbid"` rejects unknown keys, which catches typos that would otherwise be silently ignored.

**Q3. Why `logging` instead of `print`?**
Logging adds timestamps and levels, can write to a file and the console at once, and can be filtered or sent to a log system. Print output is lost when a job runs on a server.

**Q4. What does `if __name__ == "__main__"` do, and why does it matter for DataLoaders?**
It runs the code only when the file is executed directly, not when it's imported. DataLoader workers on macOS and Windows import the main script;
without the guard, each worker would start the training again. Tests also need to import functions without starting a run.

**Q5. How do you make a training run reproducible and traceable?**
Seed Python, NumPy and PyTorch (and the DataLoader's generator); fix the data split; save the exact config; log the git commit, library versions and device;
version or checksum the data. On GPUs, full determinism also needs deterministic algorithms, at some speed cost.

**Q6. What is early stopping, and which weights do you keep?**
Stop training when the validation metric hasn't improved for a set number of epochs (the patience). Keep the weights from the best validation epoch, not the last one.

**Q7. What's the difference between `best.pt` and `last.pt`? Why save `last.pt` every epoch?**
`best.pt` holds the best weights and config, for evaluation and serving. `last.pt` holds everything needed to resume: weights, optimizer, epoch, counters and the CPU and GPU random states.
Reseeding the shuffle with `seed + epoch` makes the batch order after a resume the same as without the stop.
Saving it every epoch means a crash or a reclaimed spot instance costs at most one epoch.

**Q8. How do you test ML code?**
Shape and dtype tests, config validation, a checkpoint round trip, and an end-to-end smoke test on a little data. The most useful is overfitting one small batch:
a correct setup drives the loss close to zero, so if it can't, something is broken.

**Q9. Why is the first epoch slower when `num_workers > 0`?**
Starting the worker processes takes time; on macOS each one starts a new Python process and imports PyTorch. `persistent_workers=True` keeps them alive between epochs, so only the first epoch pays.

**Q10. How do you run many experiments with different settings?**
Override the config from the command line (or with Hydra), give each run its own folder, and log everything to an experiment tracker.
For hyperparameter searches, a tool such as Optuna or W&B Sweeps launches the runs.

**Q11. How would you run this training on a cloud GPU?**
Package it in a Docker image with pinned dependencies, read the data from object storage, launch it as a job (a cloud ML service, Kubernetes, or a plain VM),
write checkpoints to durable storage so it can resume on spot instances, and track the run in MLflow or W&B.

**Q12. What would you log for every training run?**
The config, git commit, library versions, device, data version, per-epoch train and validation metrics, the best epoch, the test result, and timing.

### Tricky

**T1. Your YAML says `learning_rate`, but the code reads `lr`, and training silently used the default. How do you prevent this?**
Validate the config with a schema that forbids unknown keys (Pydantic `extra="forbid"`), so the typo fails immediately instead of being ignored.

**T2. Is setting a seed enough to get identical results on a GPU?**
No. Some GPU kernels are non-deterministic, and results also differ across hardware and library versions. You also need `torch.use_deterministic_algorithms(True)`, at a speed cost, and the same environment.

**T3. Why keep `last.pt` if you already save the best checkpoint?**
`best.pt` is for serving; it can be many epochs old and lacks the optimizer and random states. `last.pt` lets you resume exactly after a crash or a reclaimed spot instance.

**T4. All your tests pass. Is the model good?**
Tests catch wiring bugs (shapes, dtypes, configs, a model that can't learn). Model quality needs separate evaluation on held-out data.

### Scenario

**S1. A training job on a spot instance was killed at epoch 37 of 50.**
Resume from `last.pt` with the weights, optimizer, scheduler, epoch, early-stopping counter and random states, with the shuffle seeded per epoch. Write checkpoints to durable storage, not the instance's disk.

**S2. A colleague can't reproduce your reported accuracy.**
Compare the saved config, git commit, data version (checksums), seeds, library versions and hardware. A run folder or experiment tracker with all of these makes the difference easy to find.

**S3. You need 20 runs with different learning rates overnight.**
Use command-line overrides (or a sweep tool such as Optuna, W&B Sweeps or Hydra), give each run its own folder, track them in MLflow or W&B, and use early stopping to cut bad runs short.
