# 04 — CNNs and Transfer Learning: Interview Questions

For GenAI engineer, applied AI engineer and agentic AI engineer interviews. Each topic has three kinds of question:
- **Must-know:** asked in almost every interview.
- **Tricky:** questions with a trap or a common wrong answer.
- **Scenario:** "this happened in a real project, what do you do?"

The answers are short enough to say out loud. The notebook linked under each topic has the details and experiments.

## Contents

- [1. CNNs and transfer learning](#1-cnns-and-transfer-learning)

## 1. CNNs and transfer learning

Notebook: [1-cnn-and-transfer-learning.ipynb](1-cnn-and-transfer-learning.ipynb)

### Must-know

**Q1. Why use CNNs instead of MLPs for images, in 30 seconds?**
Convolutions use small filters that look at local patches and are shared across the whole image. That keeps the 2D structure, needs far fewer parameters,
and detects a pattern wherever it appears. Stacked layers build features from edges to objects, so CNNs learn images with much less data than MLPs.

**Q2. How do you compute a convolution's output size and parameter count?**
Output = (input + 2·padding − kernel) / stride + 1, rounded down. Parameters = kernel × kernel × in_channels × out_channels + out_channels for the biases.
A 3×3 convolution from 64 to 128 channels has 73,856 parameters, whatever the image size.

**Q3. What do padding and stride do?**
Padding adds zeros around the border so the output keeps its size and border pixels are used fully; 3×3 with padding 1 is "same" padding.
Stride is the step between filter positions; stride 2 halves the height and width.

**Q4. Max pooling vs average pooling? What is global average pooling?**
Max pooling keeps the strongest response in each window ("is the feature here?"); average pooling keeps the mean. Global average pooling averages each whole feature map into one value,
replacing a large flattened dense layer and making the head small and size-independent.

**Q5. What is the receptive field, and why stack 3×3 convolutions?**
The region of the input that one output depends on; it grows with depth. Three 3×3 layers cover 7×7 with about half the parameters of one 7×7 layer and add more non-linearities.

**Q6. What are 1×1 convolutions for?**
They mix information across channels at each pixel, without looking at neighbours: a cheap way to reduce or increase the number of channels (bottlenecks in ResNet and Inception).

**Q7. What is a depthwise separable convolution?**
A per-channel 3×3 spatial filter (depthwise) followed by a 1×1 convolution that mixes channels (pointwise). It needs several times fewer parameters and operations; MobileNet and EfficientNet are built on it.

**Q8. Translation equivariance vs invariance?**
A convolution is equivariant: shift the input and the feature map shifts by the same amount. Pooling and global pooling make the final prediction approximately invariant: the class doesn't change when the object moves a little.

**Q9. Feature extraction or fine-tuning: when do you use each?**
Feature extraction (frozen backbone, new head) for very little data or a task similar to the pretraining data: fast and hard to overfit.
Fine-tuning (all layers, about 10x lower learning rate) when there is more data or the domain differs; it adapts the features and usually scores higher (section 8).

**Q10. You froze a pretrained backbone with `requires_grad=False`, but its results are poor. What might be wrong?**
BatchNorm layers still update their running statistics in train mode, so the "frozen" features keep shifting towards the new data's statistics.
Keep the backbone in `eval()` mode while training the head. In section 8 this alone moved accuracy from 0.743 to 0.830. Also check that the inputs use the pretraining normalization and channels.

**Q11. What data augmentation would you use for images, and what should you avoid?**
Flips, small rotations and shifts, random crops and scaling, colour jitter, plus RandAugment, mixup or CutMix. Apply them only to training data, and avoid changes that alter the label
(flipping text or digits, colour changes when colour is the class).

**Q12. CNN vs Vision Transformer?**
CNNs build in locality and translation equivariance, so they learn well from less data and run efficiently. ViTs split images into patches and use attention, with fewer built-in assumptions;
they need more data or pretraining but scale better and capture global context. With large-scale pretraining, both perform well.

**Q13. Why does a GPU speed up this CNN much more than the MLP from 02.2?**
A convolution does many multiply-adds per value read from memory (every filter at every position), which is exactly the parallel work GPUs are built for.
The small MLP had too little work per step to hide the GPU's fixed costs.

### Tricky

**T1. Is a convolution translation invariant?**
No, it's translation *equivariant*: shift the input and the feature map shifts the same way. Pooling and global average pooling make the final prediction approximately invariant.

**T2. A 1×1 convolution looks at a single pixel. Why is it useful?**
It mixes information across channels at each position, a cheap way to change the number of channels. ResNet and Inception use it for bottlenecks.

**T3. Convolutions save parameters, yet the small CNN had more parameters than the MLP. Why?**
Almost all of them were in the dense classifier after flattening the feature maps. That's why deeper CNNs end with global average pooling.

**T4. Should test images get the same random augmentation as training images?**
No. Test images stay unchanged, apart from deterministic preprocessing. The exception is test-time augmentation, which deliberately averages predictions over several augmented copies.

### Scenario

**S1. You have only 500 labelled product photos.**
Start from a pretrained backbone, train a new head with the backbone frozen (in eval mode) as a baseline, add augmentation, then fine-tune all layers with a low learning rate.
Use cross-validation, because the validation set is small.

**S2. The model works on studio photos but fails on customers' phone photos.**
That's distribution shift. Collect and label some real phone photos, augment for lighting, blur and angles, fine-tune on the mix, and monitor accuracy on real traffic.

**S3. The image model must run on a phone.**
Use an efficient architecture (MobileNet, EfficientNet), quantize it, possibly distill from a bigger model, lower the input resolution, and export to a mobile format (Core ML, TFLite or ONNX).
