# Digit Classification

This project implements a simple 2-layer MLP (Multi-Layer Perceptron) for MNIST digit classification, consisting of two versions demonstrating pure C implementation for CPU and CUDA kernels implementation for GPU.

**Architecture**: 784 -> 1024 -> 10 (input -> hidden -> output)  
**Dataset**: 10,000 MNIST training samples, batch size 32, 10 epochs  
**Activation**: ReLU, Loss: Cross-entropy, Optimizer: SGD (lr=0.01)


### v1.c - C/CPU Implementation
- **Framework**: Pure C implementation
- **Features**:
  - Manual memory management
  - Detailed timing instrumentation per operation
  - CPU-optimized matrix operations
- **Purpose**: Shows CPU performance baseline and prepares for GPU porting

### v2.cu - CUDA Kernels
- **Framework**: CUDA C with custom kernels
- **Features**:
  - Custom matrix multiplication kernels
  - Element-wise operations (ReLU, bias, softmax) on GPU
  - Manual memory transfers between host and device
- **Purpose**: GPU implementation with basic CUDA kernels

## Usage

```bash
# Run each version
gcc -o v1 v1.c -lm && ./v1                              # C CPU 
nvcc -arch=native -o v2 v2.cu && ./v2                   # CUDA kernels
```

## Performance Comparison

Measured on RTX 3090 (Ampere architecture):

| Version | Implementation | Time | Speedup vs v3 | Final Loss |
|---------|----------------|------|---------------|------------|
| v1.c    | C CPU          | 90.6s | 1x (baseline) | 0.142 |
| v2.cu   | Naive CUDA     | 0.9s | 100x | 0.142 |

