# Hinton V1

**A GPT-style language model built from scratch using PyTorch.**




\


## Overview

Hinton V1 is an experimental autoregressive language model developed under Hinton64 AI to explore the fundamental architecture, training mechanisms and computational requirements of large language models.

The project implements a GPT-style decoder-only Transformer from scratch using PyTorch, without relying on pretrained language models.

## Objectives

- Understand language model architecture from first principles.
- Implement tokenization, embeddings and causal self-attention.
- Train a language model using next-token prediction.
- Explore efficient training on consumer hardware.
- Establish a foundation for future language model development.

## Architecture

```text
Input Text
    |
BPE Tokenizer
    |
Token IDs
    |
Token + Positional Embeddings
    |
Transformer Blocks (x4)
    |
    |-- Layer Normalization
    |-- Multi-Head Causal Attention
    |-- Residual Connection
    |-- Feed-Forward Network
    |-- Residual Connection
    |
Final Layer Normalization
    |
Language Modeling Head
    |
Next-Token Prediction
```

## Model Configuration

| Parameter                | Value                    |
| ------------------------ | ------------------------ |
| Architecture             | Decoder-only Transformer |
| Vocabulary size          | 2,048                    |
| Context length           | 128 tokens               |
| Embedding dimension      | 128                      |
| Attention heads          | 4                        |
| Attention head dimension | 32                       |
| Transformer layers       | 4                        |
| Feed-forward dimension   | 512                      |
| Activation function      | GELU                     |
| Batch size               | 8                        |
| Planned parameter count  | \~1.07 million           |
| Planned optimizer        | AdamW                    |
| Planned learning rate    | 3e-4                     |
| Training objective       | Next-token prediction    |
| Dataset                  | TinyStories              |
| Compute backend          | Apple MPS / CPU          |

## Project Structure

```text
Hinton-V1/
├── download.py       # Dataset collection
├── tokenizer.py      # BPE tokenizer training
├── tokenizer.json    # Trained tokenizer
├── prepare.py        # Dataset encoding
├── batch.py          # Training batch generation
├── embeddings.py     # Token and positional embeddings
├── attention.py      # Single-head causal attention
├── multihead.py      # Multi-head attention
├── feedforward.py    # Feed-forward neural network
├── block.py          # Transformer block
├── .gitignore
└── README.md
```

## Dataset

Hinton V1 uses the TinyStories dataset, a collection of short synthetic stories designed for training small language models.

The initial dataset configuration consists of:

- 10,000 training stories
- 1,000 validation stories
- Byte Pair Encoding (BPE)
- A vocabulary of 2,048 tokens

Dataset files are excluded from the repository and can be generated locally.

## Technology Stack

- Python 3.12
- PyTorch
- Hugging Face Tokenizers
- Hugging Face Datasets
- NumPy
- Apple Metal Performance Shaders (MPS)

## Installation

```bash
git clone https://github.com/chandrahaasvemuri/Hinton-v1.git
cd Hinton-v1

python3.12 -m venv venv
source venv/bin/activate

pip install torch numpy datasets tokenizers==0.21.4
```

## Data Preparation

```bash
python download.py
python tokenizer.py
python prepare.py
```

## Development Roadmap

- [x] Dataset collection
- [x] BPE tokenizer
- [x] Dataset preprocessing
- [x] Batch generation
- [x] Token and positional embeddings
- [x] Causal self-attention implementation
- [x] Multi-head attention implementation
- [x] Feed-forward network implementation
- [x] Transformer block implementation
- [ ] Complete GPT architecture
- [ ] Training pipeline
- [ ] Validation and loss analysis
- [ ] Model checkpointing
- [ ] Autoregressive text generation
- [ ] Performance benchmarking
- [ ] Model optimization

## Hardware

The model is being developed on an Apple MacBook Air M1 with 8 GB of unified memory, exploring the feasibility of language model development on accessible consumer hardware.

## Current Status

Hinton V1 is currently under active development. The foundational Transformer components have been implemented. Full model integration, training and evaluation are pending.

## Future Direction

Hinton V1 serves as a foundational experiment for developing increasingly capable and computationally efficient language models through iterative research, experimentation and optimization.

## Developer

**Chandrahas Vemuri**

[GitHub](https://github.com/chandrahaasvemuri)

Developed under **Hinton64 AI**

---

**Hinton64 AI | Build. Improve. Supply.**
