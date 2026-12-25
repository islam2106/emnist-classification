# EMNIST Handwritten Character Classification

A fully connected neural network in TensorFlow/Keras that classifies handwritten characters from the **EMNIST Balanced** dataset (47 classes: digits, upper-case letters and some lower-case letters).

The point of the project is not only accuracy. The point is to **measure overfitting, test which regularization technique actually fixes it, and then tune the hyperparameters systematically** — and to be honest about what each step was worth.

---

## Results

Every model is trained on the same split with the same loss (`sparse_categorical_crossentropy`) for up to 45 epochs.

| Model | Train loss | Val loss | Train acc | Val acc | Gap (train − val) |
|---|---|---|---|---|---|
| Baseline (ReLU) | 0.101 | 1.266 | 96.08% | 83.11% | +12.97 pts |
| Baseline (tanh) | 0.123 | 0.825 | 95.19% | 81.29% | +13.90 pts |
| Dropout (p = 0.3) | 0.439 | **0.464** | 85.22% | 85.51% | −0.29 pts |
| L2 (λ = 1e-4) | 0.369 | 0.840 | 92.48% | 83.32% | +9.17 pts |
| Dropout + L2 | 0.757 | 0.665 | 82.24% | 85.33% | −3.09 pts |
| **Final (tuned + Dropout)** | 0.299 | **0.393** | 88.86% | **86.64%** | **+2.22 pts** |

**Test set (18,800 images, used once at the end): accuracy 86.46%, loss 0.4018.**

### What the numbers say

- **The baseline overfits badly.** Training accuracy climbs to 96.1% while validation stays at 83.1%, and validation loss rises to 1.27 — it starts climbing at epoch 6 and never recovers. The model is memorising, and it is also over-confident on unseen data.
- **Dropout is the technique that works.** Validation accuracy rises 2.4 points and validation loss drops from 1.27 to 0.46. Training accuracy falls to 85.2%, which is expected: training is deliberately harder because neurons are randomly disabled, and the training metric is measured with Dropout still active.
- **L2 at 1e-4 is too weak to matter.** Validation accuracy moves by 0.2 points and the gap stays above 9 points.
- **Combining them adds nothing.** Dropout + L2 lands on the same validation accuracy as Dropout alone (85.33% vs 85.51%), so the extra penalty only costs complexity. Loss values for L2 models include the penalty term, so they are not directly comparable to the baseline.
- **ReLU beats tanh**, but not by much: +1.8 points on validation accuracy. The interesting part is the loss — tanh ends at 0.83 against ReLU's 1.27, so tanh is less over-confident even though it is behind on accuracy. ReLU was kept for the rest of the project.

**Conclusion:** Dropout carries the model, and tuning sits on top of it. The two gains are roughly additive: the best hyperparameters were worth **1.11 points** on their own and Dropout was worth **2.40**.

---

## Dataset

EMNIST Balanced, loaded with `tensorflow_datasets` (`emnist/balanced`):

- 131,600 images, 28×28 pixels, grayscale
- 47 classes, perfectly balanced: 2,400 training and 400 test images per class (imbalance ratio 1.0, standard deviation 0)

Because the prior is uniform, accuracy is a fair metric and no resampling or class weighting is needed.

**Split used in this project**

| Split | Images | Purpose |
|---|---|---|
| Train | 101,520 | Fitting |
| Validation | 11,280 | Watching overfitting, Early Stopping, tuning |
| Test | 18,800 | Only touched at the very end |

The validation set is a stratified 10% of the original training split, so every class has exactly 240 images in it.

---

## Preprocessing

1. **Fix the orientation.** EMNIST stores the images rotated 90°, so the axes are swapped with `np.transpose(x, (0, 2, 1, 3))`. Without this the characters are sideways and a dense network has no way to know they should be upright.
2. **Scale to [0, 1].** Pixels are cast to `float32` and divided by 255, which keeps the gradients small and training stable.
3. **Keep the (28, 28, 1) shape.** The images are grayscale; a `Flatten` layer inside the model turns each image into 784 features.
4. **Integer labels.** Labels stay as numbers 0–46 with `sparse_categorical_crossentropy`, so one-hot encoding is not needed.

---

## Models

Every model is a plain feed-forward network: `Flatten` → `Dense` layers with ReLU → `Dense(47, softmax)`.

- **Baseline:** `512 → 256 → 128 → 64`, no regularization
- **Dropout:** `Dense(512) → Dropout(0.3) → Dense(256) → Dropout(0.3)`
- **L2:** the same stack with `kernel_regularizer=regularizers.l2(1e-4)`
- **Dropout + L2:** both applied together
- **Final model:** `3 × Dense(1024)` with Dropout, Adam at 1e-4, batch size 512

---

## Hyperparameter search

- **Method:** Random Search. The full space is 3 × 5 × 4 × 4 × 3 = 720 combinations, so 24 were sampled with a fixed seed of 42.
- **Search space:** optimizer (Adam, RMSprop, SGD with momentum 0.9), learning rate (1e-2 → 1e-4), batch size (64–512), neurons per layer (128–1024), hidden layers (2–4)
- **Early Stopping** on `val_loss` in every trial (patience 5, `restore_best_weights=True`), maximum 45 epochs
- **Selection metric:** validation accuracy, then validation loss

**Best configuration found**

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Batch size | 512 |
| Neurons per hidden layer | 1024 |
| Hidden layers | 3 |
| Validation loss | 0.4682 |
| Validation accuracy | 84.22% |
| Best epoch | 20 (stopped at 25) |

Adam with a small learning rate took first, third and fourth place. SGD needed a learning rate two orders of magnitude larger to compete, and the RMSprop trials with a large learning rate were the worst in the search.

---

## Where the model still fails

The most frequent mistakes are between characters that are genuinely similar in handwriting: `L → 1`, `F → f`, `I → 1`, `f → F`, `0 ↔ O`, `9 ↔ q`, `9 ↔ g`, `2 ↔ Z`.

This is the expected failure mode for a dense network: the same pixel pattern can belong to two classes, and nothing in the architecture models the shape difference between them.

---

## How to run

1. Open the notebook in Google Colab (or Jupyter with TensorFlow installed).
2. Install the extra dependency: `pip install tensorflow-datasets`
3. Run all cells. The EMNIST download is a few hundred MB, and the full 24-trial search takes roughly 20–30 minutes on a Colab GPU runtime.

---

## Files

| File | Description |
|---|---|
| `NN_final_project.ipynb` | Full notebook: data loading, preprocessing, baseline, activation comparison, regularization experiments, random search, final model, test evaluation, error analysis |
| `README.md` | This document |

---

## What I would do next

- Add a convolutional model (Conv2D + pooling). A dense network throws away the spatial structure of the image, which is exactly the information needed to separate `O` from `0` and `L` from `1`.
- Compare the tuned model against the Dropout-only model on the test set, so the cost of tuning is visible.
- Try data augmentation (small rotations and shifts) as a fourth regularization technique.
- Export the final model and build a small demo that takes a drawn character and predicts its class.
