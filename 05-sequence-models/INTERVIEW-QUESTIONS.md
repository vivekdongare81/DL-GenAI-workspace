# 05 — Sequence Models: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. RNNs, LSTMs and GRUs](#1-rnns-lstms-and-grus)

## 1. RNNs, LSTMs and GRUs

Notebook: [1-rnn-lstm-gru.ipynb](1-rnn-lstm-gru.ipynb)

### Must-know

**Q1. How does an RNN work, in 30 seconds?**
It processes a sequence one step at a time, keeping a hidden state that summarizes everything seen so far. Each step combines the current input with the previous hidden state
using the same weights, so it handles any length. It's trained with backpropagation through time over the unrolled steps.

**Q2. Why do RNNs suffer from vanishing and exploding gradients?**
The gradient flowing back through time is multiplied by the recurrent weight matrix and the activation's derivative at every step. Over many steps it shrinks or grows exponentially.
Exploding gradients are fixed by clipping; vanishing gradients by gated cells (LSTM, GRU) or by attention.

**Q3. How does an LSTM avoid vanishing gradients?**
Its cell state is updated additively, `c_t = f ⊙ c_(t−1) + i ⊙ g`, controlled by learned gates. When the forget gate is near 1, information and gradients pass through many steps almost unchanged,
like a residual connection through time.

**Q4. LSTM vs GRU?**
The GRU merges the cell and hidden state and uses two gates (reset, update) instead of three, so it has about 25% fewer parameters and runs faster.
Performance is usually similar; LSTMs sometimes do better on very long dependencies.

**Q5. Why initialize the LSTM forget-gate bias to 1 or more?**
With a bias of 0 the forget gate starts at about 0.5, so the memory halves at every step and long-range gradients vanish before the model learns anything.
A positive bias keeps the memory open at the start. In section 6, the LSTM failed at length 20 with the default init and learned length 50 with a bias of 3.

**Q6. What are BPTT and truncated BPTT?**
BPTT unrolls the RNN over the sequence and backpropagates through every step. Truncated BPTT backpropagates through only the last k steps (carrying the hidden state forward without gradient),
which bounds memory and time but can't learn dependencies longer than k.

**Q7. How do you handle variable-length sequences in an RNN?**
Pad them to the batch's longest length, then pack them with `pack_padded_sequence` so the RNN skips the padding and returns the final state at each sequence's true end.
Mask the padding in the loss and in any pooling.

**Q8. What is a bidirectional RNN, and when can't you use one?**
Two RNNs, one reading forwards and one backwards, with their outputs concatenated, so each position sees both past and future context. It can't be used when the future isn't available:
text generation, real-time streaming or online prediction.

**Q9. What is the bottleneck in seq2seq models, and how does attention fix it?**
The encoder compresses the entire input into one fixed-size vector, which loses information for long inputs. Attention lets the decoder look at all encoder states at every step
and weight them by relevance, so nothing has to fit in one vector.

**Q10. Why did transformers replace RNNs?**
RNNs process tokens sequentially, so training can't be parallelized over time, and information between distant tokens passes through many steps.
Transformers use attention to connect every pair of positions directly and process all positions in parallel, which trains far faster on GPUs and scales to huge datasets.

**Q11. Are RNNs still used?**
Yes, where their fixed-size state helps: streaming speech and sensor data, small on-device models, and some forecasting. State-space models such as Mamba,
and RWKV, bring recurrent-style generation back, combined with transformer-style parallel training.

**Q12. What's the difference between `output` and `h_n` from `nn.LSTM`?**
`output` holds the last layer's hidden state at every time step: shape (batch, time, directions × hidden). `h_n` (and `c_n`) holds only the final step's state for every layer and direction:
shape (layers × directions, batch, hidden). Use `output` for tagging and attention, `h_n` (or the last real output) for classification.

### Tricky

**T1. Does gradient clipping fix vanishing gradients in RNNs?**
No. Clipping only caps gradients that are too large (exploding). Vanishing gradients need gated cells, better initialization (open forget gates) or attention.

**T2. Why can't you use a bidirectional LSTM to generate text?**
Its backward direction reads the future, which doesn't exist yet while generating. Bidirectional models suit tagging and classification, where the whole sequence is available.

**T3. A default-initialized LSTM did worse than a plain RNN on a memory task. How?**
PyTorch starts the forget gate at about 0.5, so the memory halves at every step until the model learns otherwise. Setting the forget-gate bias to 1 or more fixes it.

**T4. Is an RNN cheaper than a transformer when generating?**
Per token it needs a fixed-size state, while a transformer's KV cache grows with the context. But RNNs train sequentially and handle long context worse, which is why state-space models try to get both benefits.

### Scenario

**S1. You need real-time predictions on a streaming sensor signal on a small device.**
A unidirectional GRU or LSTM (or a small streaming model) fits well: a fixed-size state, constant work per step, and no need to see the future. Quantize it for the device.

**S2. Batched training of variable-length sequences gives worse results than one sequence at a time.**
The padding isn't handled: the RNN reads the padding zeros and the final state is taken at padding. Pack the sequences (`pack_padded_sequence`) or take the output at each real last step, and mask the loss.

**S3. Training an LSTM on very long sequences runs out of memory.**
Use truncated BPTT (backpropagate through windows of k steps, carrying the state forward), shorter windows, smaller hidden sizes, or activation checkpointing; or consider a transformer with efficient attention.
