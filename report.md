# Self-Pruning Neural Network – Tredence Case Study

## 1. Objective

The objective of this project is to design a neural network that dynamically prunes its weights during training, instead of relying on post-training pruning techniques.

---

## 2. Methodology

### 2.1 Prunable Layer

A custom `PrunableLinear` layer is implemented with:

* Weight matrix W
* Bias term b
* Learnable gate_scores

The effective weights are computed as:

W' = W × sigmoid(gate_scores)

This allows each connection to be softly enabled or disabled.

---

### 2.2 Sparsity Regularization

To enforce pruning, an L1 penalty is applied:

Loss = CrossEntropyLoss + λ × Σ sigmoid(gate_scores)

This encourages the model to push gate values toward zero.

---

### 2.3 Training Strategy

* Dataset: CIFAR-10
* Model: Multi-layer Perceptron (MLP)
* Optimizer: Adam
* Separate learning rates:

  * Weights: standard learning rate
  * Gate parameters: higher learning rate for faster pruning

---

## 3. Experimental Setup

* Input size: 3072
* Hidden layers: 512, 256
* Output classes: 10
* Epochs: 15
* Batch size: 128
* Lambda values tested: [0.0, 1e-6, 1e-5, 1e-4]

---

## 4. Results

| Lambda | Accuracy (%) | Sparsity (%) |
| ------ | ------------ | ------------ |
| 0.0    | 54.36        | 18.84        |
| 1e-6   | 55.64        | 90.88        |
| 1e-5   | 53.33        | 99.12        |
| 1e-4   | 43.35        | 99.91        |

---

## 5. Observations

* Increasing λ increases sparsity.
* Extremely high sparsity (>99%) leads to significant accuracy drop.
* Moderate sparsity (~90%) can be achieved with minimal accuracy loss.

### Key Insight

At λ = 1e-6, the model achieves over **90% sparsity while maintaining baseline accuracy**, demonstrating an optimal trade-off.

---

## 6. Trade-off Analysis

The Accuracy vs Sparsity plot shows:

* Initial pruning improves efficiency without hurting performance.
* Beyond a threshold, accuracy declines rapidly.

This highlights the importance of selecting an optimal λ.

---

## 7. Visualization Insights

### Gate Distribution

* Large spike near 0 → pruned weights
* Cluster near 1 → important weights

### Accuracy vs Sparsity

* Demonstrates balance between compression and performance

### Lambda vs Sparsity

* Shows monotonic increase in pruning with λ

---

## 8. Conclusion

The self-pruning neural network successfully learns to eliminate unnecessary connections during training.

Key takeaways:

* Dynamic pruning is feasible and effective
* Significant compression (~90%) can be achieved with minimal loss
* Eliminates need for post-training pruning

---

## 9. How to Run

```bash
pip install -r requirements.txt
python main.py
```
