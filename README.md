# Self-Pruning Neural Network

## Overview

This project implements a self-pruning neural network in PyTorch that learns to remove unnecessary connections during training using learnable gating parameters.

Unlike traditional pruning methods that operate after training, this approach integrates pruning directly into the training process.

---

## Key Idea

Each weight is associated with a learnable gate:

W' = W * sigmoid(gate_scores)

* Gate values close to **0** → weight is pruned
* Gate values close to **1** → weight is retained

L1 regularization is applied to encourage sparsity.

---

## Dataset

* CIFAR-10 (image classification)

---

## Model Architecture

* Input: 3072 (32×32×3)
* Hidden Layers: 512 → 256
* Output: 10 classes
* Custom Layer: `PrunableLinear`

---

## Results (Summary)

| Lambda | Accuracy (%) | Sparsity (%) |
| ------ | ------------ | ------------ |
| 0.0    | 54.36        | 18.84        |
| 1e-6   | 55.64        | 90.88        |
| 1e-5   | 53.33        | 99.12        |
| 1e-4   | 43.35        | 99.91        |

---

## Key Insight

At λ = 1e-6, the model achieves **~90% sparsity while maintaining baseline accuracy**, demonstrating effective pruning with minimal performance loss.

---

## Visualizations

* Gate Distribution Histogram
* Accuracy vs Sparsity Trade-off
* Lambda vs Sparsity

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## Output

* Trained model logs
* Sparsity statistics
* Plots:

  * `gate_distribution.png`
  * `accuracy_vs_sparsity.png`
  * `lambda_vs_sparsity.png`

---

## Conclusion

This project demonstrates that neural networks can learn to prune themselves during training, achieving high sparsity while maintaining accuracy, eliminating the need for separate pruning pipelines.
