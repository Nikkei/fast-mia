# Fast-MIA

**Fast-MIA** is a framework for efficiently evaluating Membership Inference Attacks (MIA) against Large Language Models (LLMs). This tool enables fast execution of representative membership inference methods using vLLM.

## ✨ Features

- 🚀 **High-Throughput Shared-Cache Execution**: Evaluates 16 representative MIA methods (21 configurations) via vLLM with a shared LRU prompt-logprob cache (~5× faster for most methods and up to ~17× faster for SaMIA vs. sequential Hugging Face Transformers runs) and per-method timing/cache diagnostics.
- 🔍 **Unlabeled Corpus Audit Mode (`label_column: null`)**: Score suspect documents, articles, books, or benchmarks without ground-truth membership labels and export per-sample scores and distribution statistics.
- 📊 **Dataset Inference & Group Hypothesis Testing**: Aggregate per-chunk MIA scores across documents or domains with Welch's t-test, Mann-Whitney U, permutation tests, Holm-Bonferroni correction, Cohen's `d`, and chunk-scaling power curves (`TPR@1%FPR` & log-scale ROC included).
- 🧪 **Benchmark Integrity Diagnostic (`blind`)**: Built-in label-only TF-IDF baseline (`0` LLM forward passes) to detect temporal or surface distribution shifts in evaluation splits.
- ☁️ **Flexible Data & Cloud Scale (GPU & Cloud TPU)**: Native loaders for CSV, JSON, JSONL, Parquet, generic Hugging Face datasets, WikiMIA, and MIMIR (`datasets>=4.0` & `temporal_arxiv` supported), plus one-command job runners for GCE NVIDIA GPUs and Google Cloud TPU VMs (`v5e` / `v6e`).
- 🤖 **AI-Assisted Extensibility (`/add-mia-method`)**: Built-in coding-agent skill that scaffolds, registers, tests, and documents a new MIA method directly from a paper URL.

## 🚀 Quick Start

### Environment

Supported environments are Linux & NVIDIA GPUs. It basically supports the same [GPU requirements as vLLM](https://docs.vllm.ai/en/v0.29.0/getting_started/installation/gpu/). For example, it takes a few minutes to run using NVIDIA A100 80GB.

### Installation

```bash
# install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
# clone repository
git clone https://github.com/Nikkei/fast-mia.git
# install dependencies
cd fast-mia
uv sync
source .venv/bin/activate
```

### Execution

```bash
uv run --with 'vllm==0.29.0' python main.py --config config/sample.yaml
```

**Note**: Let vLLM select the attention backend automatically. The old `VLLM_ATTENTION_BACKEND=XFORMERS` setting is no longer supported. For T4 GPUs, set `dtype: float16` in the YAML `model` block because T4 does not support bfloat16.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eOf6JSz6vPc7Im0tMw1Us04JxbAnXXx?usp=sharing)

### Detailed Report Mode

For benchmarking with detailed outputs (metadata, per-sample scores, visualizations):

```bash
uv run --with 'vllm==0.29.0' python main.py --config config/sample.yaml --detailed-report
```

## 📚 Supported MIA Methods

Fast-MIA supports the following MIA methods:

| Type | Method Name (identifier) | Description |
|:-----|:------------------------|:------------|
| Baseline | **LOSS** (`loss`) | Uses the model's loss |
| | **PPL/zlib** (`zlib`) | Uses the ratio of information content calculated by Zlib compression |
| | **Ref** (`ref`) | Uses the difference in loss between the target model and a reference model |
| | **Blind** (`blind`) | Dataset-shift diagnostic (not a model attack) (https://github.com/ethz-spylab/Blind-MIA) |
| Token distribution | **Min-K% Prob** (`mink`) | https://github.com/swj0419/detect-pretrain-code |
| | **Min-K%++** (`minkpp`) | https://github.com/zjysteven/mink-plus-plus |
| | **DC-PDD** (`dcpdd`) | https://github.com/zhang-wei-chao/DC-PDD |
| | **AECA** (`aeca`) | https://github.com/kecy03/AECA |
| | **CAMIA** (`camia`) | Context-aware token loss sequence dynamics (https://arxiv.org/abs/2409.13745) |
| | **SURP** (`surp`) | Surprising low-entropy token selection (https://arxiv.org/abs/2407.21248) |
| Text alternation | **Lowercase** (`lower`) | Uses the ratio of loss after lowercasing the text |
| | **Neighbour** (`neighbour`) | https://github.com/justusmattern27/neighbour-mia |
| | **PAC** (`pac`) | https://github.com/yyy01/PAC |
| | **ReCaLL** (`recall`) | https://github.com/ruoyuxie/recall |
| | **Con-ReCall** (`conrecall`) | https://github.com/WangCheng0116/CON-RECALL |
| Black-box | **SaMIA** (`samia`) | https://github.com/nlp-titech/samia |

## 📖 Documentation

- [How to Use](how-to-use.md) - CLI usage and configuration guide
- [Adding Methods](adding-methods.md) - Developer guide for adding MIA methods
- [Running on Google Cloud](google-cloud.md) - Submit GPU and Cloud TPU jobs to Google Cloud
- [API Reference](api-reference.md) - Detailed API documentation

## 🔗 Links

- [GitHub Repository](https://github.com/Nikkei/fast-mia)
- [Pull Requests](https://github.com/Nikkei/fast-mia/pulls)
- [Releases](https://github.com/Nikkei/fast-mia/releases)

## 📝 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](https://github.com/Nikkei/fast-mia/blob/main/LICENSE) file for details.

## 📑 Reference

[Fast-MIA: Efficient and Scalable Membership Inference for LLMs](https://aclanthology.org/2026.acl-demo.9/) (ACL 2026 System Demonstrations)

```
@inproceedings{takahashi-ishihara-2026-fast,
  title     = "Fast-{MIA}: Efficient and Scalable Membership Inference for {LLM}s",
  author    = "Takahashi, Hiromu and Ishihara, Shotaro",
  editor    = "Durrett, Greg and Jian, Ping",
  booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 3: System Demonstrations)",
  month     = jul,
  year      = "2026",
  address   = "San Diego, California, United States",
  publisher = "Association for Computational Linguistics",
  url       = "https://aclanthology.org/2026.acl-demo.9/",
  doi       = "10.18653/v1/2026.acl-demo.9",
  pages     = "89--98",
}
```

Preprint: [arXiv:2510.23074](https://arxiv.org/abs/2510.23074)
