# ResNet-34 Implementation in PyTorch

A clean, modular, and concise implementation of the **ResNet-34** architecture from scratch using PyTorch. This implementation utilizes custom residual units with identity mapping and projection shortcuts to prevent the vanishing gradient problem in deep networks.

## 🚀 Features

* **Custom Residual Unit:** Implements the classic basic residual block with conditional downsampling (convolutional shortcuts).
* **Dynamic Layer Construction:** Automatically constructs the 34-layer architecture based on the standard filter distributions (`[3, 4, 6, 3]` blocks).
* **Adaptable Classification Head:** Uses `nn.LazyLinear` to seamlessly handle the final feature mapping to your target classes without manual feature calculations.

---

## 🛠️ Architecture Overview

ResNet-34 replaces standard stacked layers with residual blocks. The architecture is configured as follows:

| Stage | Output Size | Kernels / Blocks | Stride |
| :--- | :--- | :--- | :--- |
| **Conv1** | $112 \times 112$ | $7 \times 7, 64$ | 2 |
| **Max Pool** | $56 \times 56$ | $3 \times 3$ | 2 |
| **Layer 1** | $56 \times 56$ | $\begin{bmatrix} 3 \times 3, 64 \\ 3 \times 3, 64 \end{bmatrix} \times 3$ | 1 |
| **Layer 2** | $28 \times 28$ | $\begin{bmatrix} 3 \times 3, 128 \\ 3 \times 3, 128 \end{bmatrix} \times 4$ | 2 |
| **Layer 3** | $14 \times 14$ | $\begin{bmatrix} 3 \times 3, 256 \\ 3 \times 3, 256 \end{bmatrix} \times 6$ | 2 |
| **Layer 4** | $7 \times 7$ | $\begin{bmatrix} 3 \times 3, 512 \\ 3 \times 3, 512 \end{bmatrix} \times 3$ | 2 |
| **Avg Pool** | $1 \times 1$ | Global Average Pooling | - |

---