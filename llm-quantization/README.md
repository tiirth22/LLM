# LLM Quantization & Inference Benchmarking Framework

A comprehensive framework for compressing, evaluating, and benchmarking Large Language Models using state-of-the-art quantization techniques. This project streamlines the process of reducing model size, improving inference efficiency, and analyzing performance trade-offs across multiple quantization strategies.

The framework supports end-to-end workflows including model compression, benchmarking, evaluation, checkpoint inspection, and deployment validation, making it suitable for both research and production-oriented experimentation.

---

## Overview

Deploying modern LLMs efficiently often requires balancing model quality, inference speed, memory consumption, and hardware constraints. This project provides a unified environment for exploring those trade-offs through a collection of quantization and benchmarking utilities.

Using a single workflow, users can:

* Quantize LLMs using multiple compression techniques
* Benchmark inference performance and memory utilization
* Evaluate downstream task accuracy
* Inspect model checkpoints and runtime configurations
* Compare quantization strategies through automated analysis

The framework is designed around reproducible experimentation and scalable benchmarking.

---

## Key Features

### Multiple Quantization Strategies

The framework supports several industry-standard quantization approaches:

| Method         | Description                                          |
| -------------- | ---------------------------------------------------- |
| FP8-W8A8       | FP8 dynamic quantization for weights and activations |
| INT8-W8A16     | GPTQ-based INT8 weight quantization                  |
| INT8-W8A8      | SmoothQuant with quantized activations               |
| INT8-W8A16-RTN | Round-To-Nearest post-training quantization          |
| INT4-W4A16     | GPTQ-based 4-bit quantization                        |
| INT4-W4A16-AWQ | Activation-Aware Weight Quantization                 |

### Unified Compression Pipeline

Instead of maintaining separate scripts for each quantization approach, a single configurable pipeline handles all supported methods, reducing setup complexity and improving reproducibility.

### Automated Benchmarking

Measure:

* Model loading time
* GPU memory consumption
* Sequential inference latency
* Batch inference latency
* Throughput (tokens/sec)

### Quantitative Evaluation

Assess model quality using established NLP benchmarks including:

* GSM8K
* HellaSwag
* PIQA
* ARC-Easy

### Model Inspection Utilities

Analyze:

* Checkpoint metadata
* Tensor data types
* Quantization formats
* Runtime configuration
* vLLM compatibility

---

# Project Architecture

```text
Base Model
    │
    ▼
Compression Pipeline
    │
    ├── FP8
    ├── INT8 (GPTQ)
    ├── INT8 (SmoothQuant)
    ├── INT8 (RTN)
    ├── INT4 (GPTQ)
    └── INT4 (AWQ)
    │
    ▼
Quantized Models
    │
    ├── Performance Benchmarking
    ├── Accuracy Evaluation
    ├── Runtime Inspection
    └── Comparative Analysis
```

---

## Repository Structure

```text
.
├── compress.py
├── benchmark.py
├── inspect_model.py
├── download_model.py
├── vllm_test.py

├── run_benchmark.sh
├── run_benchmark_lm-eval.sh
├── run_inspection.sh

├── perf_results/
├── eval_results/
├── inspect_results/

├── analysis_summary.md
├── examples/
└── kv-quantization/
```

---

## Installation

### Requirements

* Python 3.8+
* CUDA-enabled GPU
* PyTorch
* NVIDIA CUDA Toolkit

Install dependencies:

```bash
pip install transformers
pip install torch
pip install llmcompressor
pip install vllm
pip install datasets
pip install safetensors
pip install pynvml
pip install lm-eval
```

---

## Workflow

### Step 1: Download a Base Model

```bash
python download_model.py
```

By default, the framework downloads:

```text
Meta-Llama-3-8B-Instruct
```

---

### Step 2: Apply Quantization

Example:

```bash
python compress.py \
    --compression_type INT4-W4A16
```

Custom configuration:

```bash
python compress.py \
    --compression_type INT8-W8A8 \
    --num_calibration_samples 1024 \
    --max_sequence_length 4096
```

Generated checkpoints are automatically stored in dedicated output directories.

---

### Step 3: Benchmark Inference Performance

```bash
python benchmark.py \
    --model llama3_8b-INT8-W8A8
```

Or benchmark every generated model:

```bash
bash run_benchmark.sh
```

Metrics collected include:

* GPU memory usage
* Inference latency
* Throughput
* Model load duration

---

### Step 4: Evaluate Model Quality

```bash
lm_eval \
    --model vllm \
    --tasks gsm8k,hellaswag,piqa,arc_easy
```

This stage measures the impact of quantization on downstream task performance and reasoning ability.

---

### Step 5: Inspect Checkpoints

```bash
python inspect_model.py \
    llama3_8b-INT4-W4A16
```

The inspection utility provides detailed visibility into checkpoint structure and quantization metadata.

---

## Quantization Techniques

### FP8 Dynamic Quantization

* No calibration required
* Fastest compression workflow
* Best suited for modern Ada/Hopper GPUs

### GPTQ

* Weight-only quantization
* Excellent accuracy retention
* Suitable for production deployment

### SmoothQuant

* Quantizes both weights and activations
* Improved hardware efficiency
* Reduced runtime memory usage

### RTN (Round-To-Nearest)

* Lightweight post-training quantization
* Minimal preprocessing overhead

### AWQ

* Activation-aware optimization
* Strong accuracy retention under 4-bit compression
* Efficient for memory-constrained deployments

---

## Experimental Analysis

The framework enables direct comparison of:

* Compression ratio
* Accuracy degradation
* Memory savings
* Inference throughput
* Latency reduction

This makes it easy to identify the most effective quantization strategy for a target deployment environment.

---

## Use Cases

* LLM deployment on limited GPU hardware
* Quantization research and experimentation
* Inference optimization studies
* Benchmarking compression techniques
* Production readiness evaluation
* Efficient serving with vLLM

---

## Future Enhancements

* Support for additional quantization backends
* Multi-GPU benchmarking
* Quantized KV-cache optimization
* Automated report generation
* Distributed evaluation pipelines
* Integration with TensorRT-LLM

---

## Tech Stack

**Machine Learning:** PyTorch, Transformers, Datasets

**Inference:** vLLM

**Quantization:** GPTQ, AWQ, SmoothQuant, FP8, RTN

**Evaluation:** LM-Evaluation-Harness

**Hardware Monitoring:** NVIDIA NVML

**Deployment Environment:** CUDA-enabled GPUs

---

## Author

Developed as a research and engineering project focused on understanding the practical trade-offs between model compression, inference efficiency, and downstream task performance in Large Language Models.
