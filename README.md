# LLM Optimization Projects

This repository contains multiple projects focused on improving the efficiency, adaptability, and deployment of Large Language Models (LLMs). The projects explore different stages of the LLM lifecycle, ranging from parameter-efficient fine-tuning to inference-time optimization through quantization and benchmarking.

The primary goal of this repository is to provide practical implementations of modern LLM optimization techniques while developing a deeper understanding of the underlying algorithms and systems.

---

# Projects

## 1. QLoRA-LLM

A custom implementation of Quantized Low-Rank Adaptation (QLoRA) built using PyTorch and BitsAndBytes without relying on Hugging Face PEFT.

### Overview

QLoRA enables memory-efficient fine-tuning of Large Language Models by combining:

* 4-bit quantization
* Low-Rank Adaptation (LoRA)
* Frozen pretrained weights
* Parameter-efficient training

This project implements the complete QLoRA workflow from scratch, providing greater flexibility and insight into how modern fine-tuning techniques operate internally.

### Features

* Custom LoRA layer implementation
* 4-bit NF4 and FP4 quantization
* Selective transformer layer training
* LoRA checkpoint generation
* Checkpoint merging utilities
* TensorBoard monitoring
* LLaMA-based fine-tuning pipeline

### Technologies

* PyTorch
* BitsAndBytes
* TensorBoard
* CUDA

### Key Learning Areas

* Parameter-Efficient Fine-Tuning (PEFT)
* Low-Rank Adaptation
* Quantized Training
* LLM Architecture Internals
* Memory-Efficient Optimization

---

## 2. LLM Quantization Benchmarking

A benchmarking suite for evaluating different quantization strategies on Large Language Models.

### Overview

Deploying LLMs efficiently requires balancing model quality, memory footprint, latency, and throughput. This project investigates those trade-offs through systematic benchmarking of multiple quantization approaches.

The benchmarking pipeline supports compressing models, evaluating inference performance, and analyzing the impact of quantization on downstream NLP tasks.

### Supported Quantization Methods

| Method         | Description                          |
| -------------- | ------------------------------------ |
| FP8-W8A8       | FP8 Dynamic Quantization             |
| INT8-W8A16     | GPTQ Quantization                    |
| INT8-W8A8      | SmoothQuant                          |
| INT8-W8A16-RTN | Round-To-Nearest                     |
| INT4-W4A16     | GPTQ 4-bit                           |
| INT4-W4A16-AWQ | Activation-Aware Weight Quantization |

### Features

* Automated model compression
* Performance benchmarking
* Memory profiling
* Throughput analysis
* Latency measurement
* Model inspection utilities
* Quantized checkpoint analysis

### Evaluation Benchmarks

* GSM8K
* HellaSwag
* PIQA
* ARC-Easy

### Technologies

* PyTorch
* Transformers
* vLLM
* GPTQ
* AWQ
* SmoothQuant

### Key Learning Areas

* Model Compression
* Quantization Algorithms
* Efficient Inference
* LLM Deployment
* Performance Engineering

---

# Repository Structure

```text
.
├── qlora-llm/
│   ├── configs/
│   ├── models/
│   ├── utils/
│   └── training/
│
├── llm-quantization-benchmarking/
│   ├── compress.py
│   ├── benchmark.py
│   ├── inspect_model.py
│   ├── eval_results/
│   ├── perf_results/
│   └── analysis_summary.md
│
└── README.md
```

---

# Skills Demonstrated

* Large Language Models (LLMs)
* Fine-Tuning & Adaptation
* QLoRA
* LoRA
* Quantization
* GPTQ
* AWQ
* SmoothQuant
* PyTorch
* CUDA
* vLLM
* Model Benchmarking
* Performance Optimization
* AI Infrastructure

---

# Future Work

* Multi-GPU training support
* Distributed fine-tuning
* TensorRT-LLM integration
* Quantized KV Cache experiments
* Automated benchmarking dashboards
* Additional model architectures

---

# License

Individual projects may have separate licensing requirements depending on the underlying models and datasets used. Refer to the corresponding project directories for additional details.
