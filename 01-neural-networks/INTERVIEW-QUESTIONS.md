# 01 — Neural Networks: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. Neural network from scratch](#1-neural-network-from-scratch)

## 1. Neural network from scratch

Notebook: [1-neural-network-from-scratch.ipynb](1-neural-network-from-scratch.ipynb)

### Must-know

**Q1. Explain how a neural network learns, in 30 seconds.**
Each layer computes a weighted sum of its inputs and applies a non-linear activation. The forward pass turns the inputs into a prediction,
the loss measures how wrong it is, backpropagation uses the chain rule to get the gradient of the loss for every weight,
and gradient descent moves each weight a small step against its gradient. Repeat over many mini-batches until the loss stops falling.

**Q2. Why do we need non-linear activation functions?**
Without them, any stack of linear layers equals a single linear layer, because a product of matrices is just another matrix.
The network could only draw straight boundaries and could not even learn XOR.

**Q3. ReLU vs sigmoid vs tanh vs GELU? Why is ReLU the default?**
Sigmoid (0 to 1) and tanh (−1 to 1) saturate for large inputs, so their gradients vanish in deep networks. ReLU, max(0, z), has gradient 1
for positive inputs and is cheap, so deep networks train much faster. GELU is a smooth version used in transformers, and SiLU/SwiGLU in LLaMA-style models.
Sigmoid is still used for binary outputs and softmax for multi-class outputs.

**Q4. What is the vanishing gradient problem, and how do you fix it?**
Backprop multiplies one local derivative per layer. If they are small (the sigmoid derivative is at most 0.25), the gradient reaching the
first layers is close to zero and they stop learning. Fixes: ReLU-type activations, He or Xavier initialization, batch or layer normalization,
residual connections, and gated units (LSTM, GRU) in RNNs. The opposite problem, exploding gradients, is handled with gradient clipping.

**Q5. What is a dead ReLU?**
A ReLU neuron whose input is negative for every row always outputs 0 and gets zero gradient, so it never recovers.
It is often caused by a learning rate that is too high. Leaky ReLU, GELU or a lower learning rate help.

**Q6. Explain backpropagation.**
It computes the gradient of the loss with respect to every weight in one backward pass. Starting from the loss, it applies the chain rule
layer by layer in reverse, multiplying the incoming gradient by each layer's local derivative and reusing values saved in the forward pass.
It costs roughly two forward passes, however many weights the network has.

**Q7. Why is the gradient of softmax + cross-entropy just P − Y?**
For logit zᵢ the derivative of −log(p_true) is pᵢ − 1 for the true class and pᵢ for the others, which is P − Y with Y one-hot.
That is why frameworks fuse the two (`nn.CrossEntropyLoss` takes logits): it is simpler and numerically more stable.

**Q8. Why cross-entropy rather than MSE for classification?**
With a sigmoid or softmax output, the MSE gradient contains p(1 − p), which is close to 0 when the model is confidently wrong,
so it learns slowly from its worst mistakes. Cross-entropy's gradient is p − y, large exactly when the model is very wrong.
It is also the negative log-likelihood, so minimizing it is maximum-likelihood training.

**Q9. Why not initialize all weights to zero? What are Xavier and He initialization?**
Equal weights make every neuron in a layer compute the same thing and get the same gradient, so they never become different (symmetry).
Random initialization breaks this, scaled so activations neither explode nor vanish across layers: Xavier (variance about 1/n_in) for tanh and sigmoid,
He (variance 2/n_in) for ReLU.

**Q10. Epoch vs batch vs iteration? Batch vs mini-batch vs stochastic gradient descent?**
An iteration is one update on one batch; an epoch is one pass over all the training data. Batch gradient descent uses all rows per step (smooth, slow),
stochastic uses one row (noisy), and mini-batch uses 32 to a few thousand rows: the standard, because it uses GPUs efficiently.

**Q11. What happens if the learning rate is too high or too low?**
Too low: training is slow and can stall. Too high: the loss oscillates or diverges (in section 10, learning rate 20 sent the loss to 9.9).
Tune it first, use an optimizer like Adam, and use a schedule (warm-up, then decay) for large models.

**Q12. What is gradient checking, and when do you use it?**
Comparing backprop's gradients with numerical estimates (f(w + ε) − f(w − ε)) / 2ε. It is far too slow for training, but it catches bugs
in a hand-written backward pass or a custom autograd function. A relative error around 1e-7 or below is a pass.

**Q13. Can a single perceptron learn XOR?**
No. A single neuron draws one straight boundary, and XOR's positive points (0, 1) and (1, 0) sit on opposite corners from (0, 0) and (1, 1).
One hidden layer with two non-linear neurons is enough.

**Q14. What does the universal approximation theorem say, and why go deep anyway?**
One hidden layer with enough neurons can approximate any continuous function on a bounded range. But "enough" can be enormous,
and the theorem says nothing about learning the weights. Deeper networks build features on features and need far fewer parameters for the same function.

**Q15. In PyTorch, why call `zero_grad()`, and why no softmax before `CrossEntropyLoss`?**
`.backward()` adds to the existing `.grad` values, so without `zero_grad()` every step would use the sum of all past gradients.
`CrossEntropyLoss` applies log-softmax internally for numerical stability, so it expects raw logits; an extra softmax distorts the gradients.

**Q16. Small or large batch size?**
Small batches give noisy gradient estimates: slower per epoch and worse GPU use, but the noise often helps the model generalize.
Large batches are fast and stable but usually need a higher learning rate with warm-up, and can generalize slightly worse.
In practice: use the largest batch that fits in memory, then tune the learning rate for it.

### Tricky

**T1. If you stack 50 linear layers with no activation, can the network learn XOR?**
No. Any stack of linear layers equals one linear layer (a product of matrices is a matrix), so it can still only draw a straight boundary. Depth only helps with non-linear activations in between.

**T2. Why does it matter that sigmoid's derivative is at most 0.25?**
Backprop multiplies one derivative per layer, so through 10 sigmoid layers the gradient shrinks by at least 0.25¹⁰ ≈ 1e-6. Early layers stop learning, which is why hidden layers use ReLU-type activations.

**T3. Why compute softmax after subtracting the row maximum?**
`e^z` overflows for large scores. Subtracting the maximum gives exactly the same probabilities (it cancels in the ratio) but keeps every exponent ≤ 0, so nothing overflows.

**T4. Does the universal approximation theorem mean one wide hidden layer is enough in practice?**
No. It only says such a network *exists*; it may need an enormous number of neurons and says nothing about whether training finds the weights. Deeper networks need far fewer parameters for the same function.

**T5. Does a network with more parameters than training examples always overfit?**
Not necessarily. Large networks trained with SGD, regularization and enough data often generalize well (the "double descent" observation). Judge by validation results, not parameter counts.

### Scenario

**S1. Training loss stays at about ln(number of classes) and accuracy stays at chance. What do you check?**
That the model can learn at all: the learning rate isn't zero or tiny, weights aren't initialized to one constant (symmetry), ReLUs aren't all dead, labels match inputs,
and the backward pass is correct (gradient check, or try overfitting a tiny batch).

**S2. The loss becomes NaN after a few hundred steps.**
Usually a learning rate that is too high, a softmax or log computed without numerical safeguards (no max subtraction, log of 0), or exploding gradients.
Lower the learning rate, use the fused cross-entropy, clip gradients, and find the first step where values blow up.

**S3. Your network reaches 100% training accuracy but about 60% on the test set.**
It is overfitting (or the split is leaking or mismatched). Check the split, then use more data or augmentation, regularization (weight decay, dropout), early stopping, or a smaller network.
