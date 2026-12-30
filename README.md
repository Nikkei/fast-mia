<h1 align="center">Fast-MIA</h1>

<p align="center">
  <strong>A framework for efficiently evaluating Membership Inference Attacks (MIA) against Large Language Models (LLMs).</strong><br>
  Fast execution of representative membership inference methods, powered by vLLM.
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.acl-demo.9/"><img src="https://img.shields.io/badge/ACL%202026-System%20Demonstrations-4b44ce?style=for-the-badge" alt="ACL 2026 System Demonstrations"></a>
</p>

<p align="center">
  <a href="https://nikkei.github.io/fast-mia/"><img src="https://img.shields.io/badge/docs-latest-blue?style=flat-square&logo=readthedocs&logoColor=white" alt="Documentation"></a>
  <a href="https://aclanthology.org/2026.acl-demo.9/"><img src="https://img.shields.io/badge/ACL%20Anthology-2026.acl--demo.9-ed1c24?style=flat-square" alt="ACL Anthology"></a>
  <a href="https://arxiv.org/abs/2510.23074"><img src="https://img.shields.io/badge/arXiv-2510.23074-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white" alt="Python">
</p>

## Features

- **High-Throughput Shared-Cache Execution**: Evaluates 16 representative MIA methods (21 configurations) via vLLM with a shared LRU prompt-logprob cache (~5× faster for most methods and up to ~17× faster for SaMIA vs. sequential Hugging Face Transformers runs) and per-method timing/cache diagnostics.
- **Unlabeled Corpus Audit Mode (`label_column: null`)**: Score suspect documents, articles, books, or benchmarks without ground-truth membership labels and export per-sample scores and distribution statistics.
- **Dataset Inference & Group Hypothesis Testing**: Aggregate per-chunk MIA scores across documents or domains with Welch's t-test, Mann-Whitney U, permutation tests, Holm-Bonferroni correction, Cohen's `d`, and chunk-scaling power curves (`TPR@1%FPR` & log-scale ROC included).
- **Benchmark Integrity Diagnostic (`blind`)**: Built-in model-free TF-IDF baseline (no LLM forward passes) to detect temporal or surface distribution shifts in evaluation splits.
- **Flexible Data & Cloud Scale (GPU & Cloud TPU)**: Native loaders for CSV, JSON, JSONL, Parquet, generic Hugging Face datasets, WikiMIA, and MIMIR (`datasets>=4.0` & `temporal_arxiv` supported), plus one-command job runners for GCE NVIDIA GPUs and Google Cloud TPU VMs (`v5e` / `v6e`).
- **AI-Assisted Extensibility (`/add-mia-method`)**: Built-in coding-agent skill that scaffolds, registers, tests, and documents a new MIA method directly from a paper URL.

### Supported Inference Methods

Currently, the following methods are supported.
The identifier is the name used in this framework's configuration.

| Type      | Method Name (identifier)     | Description                                                        |
|:----------|:-----------------|:-------------------------------------------------------------------|
| Baseline | **LOSS** (`loss`) | Uses the model's loss |
|| **PPL/zlib** (`zlib`) | Uses the ratio of information content calculated by Zlib compression |
|| **Ref** (`ref`) | Uses the difference in loss between the target model and a reference model |
|| **Blind** (`blind`) | Dataset-shift diagnostic (not a model attack) (https://github.com/ethz-spylab/Blind-MIA) |
| Token distribution | **Min-K% Prob** (`mink`) | https://github.com/swj0419/detect-pretrain-code |
|| **Min-K%++** (`minkpp`) | https://github.com/zjysteven/mink-plus-plus |
|| **DC-PDD** (`dcpdd`) | https://github.com/zhang-wei-chao/DC-PDD |
|| **AECA** (`aeca`) | https://github.com/kecy03/AECA |
|| **CAMIA** (`camia`) | Context-aware token loss sequence dynamics (https://arxiv.org/abs/2409.13745) |
|| **SURP** (`surp`) | Surprising low-entropy token selection (https://arxiv.org/abs/2407.21248) |
| Text alternation | **Lowercase** (`lower`) | Uses the ratio of loss after lowercasing the text |
|| **Neighbour** (`neighbour`) | https://github.com/justusmattern27/neighbour-mia |
|| **PAC** (`pac`) | https://github.com/yyy01/PAC |
|| **ReCaLL** (`recall`) | https://github.com/ruoyuxie/recall |
|| **Con-ReCall** (`conrecall`) | https://github.com/WangCheng0116/CON-RECALL |
| Black-box | **SaMIA** (`samia`) | https://github.com/nlp-titech/samia |

## Quick Start

### Environment

Supported environments are Linux & NVIDIA GPUs.
It basically supports the same [GPU requirements as vLLM](https://docs.vllm.ai/en/v0.29.0/getting_started/installation/gpu/).
For example, it takes a few minutes to run using NVIDIA A100 80GB.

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

## How to Use

1. Create a configuration file (refer to `config/sample.yaml`)
2. Run the following command:

```bash
uv run --with 'vllm==0.29.0' python main.py --config config/your_own_configuration.yaml
```

### Output

By default, results are saved to `results/YYYYMMDD-HHMMSS/`:
- `config.yaml` - Copy of the configuration used
- `results.csv` - Summary metrics (AUROC, FPR@95, TPR@5, TPR@1) and per-method timing/cache stats (or score distribution statistics in unlabeled audit mode)
- `report.txt` - Human-readable summary report

### Detailed Report Mode

For benchmarking and paper-ready outputs, use `--detailed-report`:

```bash
uv run --with 'vllm==0.29.0' python main.py --config config/sample.yaml --detailed-report
```

This generates:
- `config.yaml` - Copy of the configuration used
- `results.csv` - Summary metrics
- `detailed_scores.csv` - Per-sample scores for each method
- `metadata.json` / `metadata.yaml` - Execution conditions (model, data, git info, timing)
- `report.txt` - Human-readable summary
- `figures/` - Linear and log-scale ROC curves, score distributions, metrics comparison (plus chunk-scaling plots when Dataset Inference is enabled)

Please visit our [How to Use](https://nikkei.github.io/fast-mia/how-to-use/) to learn more.

## Performance Comparison

Compared with sequential Hugging Face Transformers implementations, Fast-MIA runs **~5× faster across standard white-box methods** (and up to **17.3× faster** on black-box `SaMIA`) while achieving nearly identical AUROC (see the LLaMA 30B comparison below).

Below is a single-pass unified benchmark of all Fast-MIA methods on `EleutherAI/pythia-2.8b` (`swj0419/WikiMIA`, `text_length=32`, `--seed 42`) running on a single NVIDIA L4 (24GB). Methods that share `prompt_logprobs` outputs reuse the cached vLLM pass from `loss`.

| Type | Method | AUROC | FPR@95 | TPR@5 | TPR@1 | Time |
|:-----|:-------|------:|-------:|------:|------:|-----:|
| Baseline | LOSS (`loss`) | 0.6135 | 0.8972 | 0.1473 | 0.0646 | 9.0s |
| | PPL/zlib (`zlib`) | 0.6214 | 0.8895 | 0.1602 | 0.0413 | 0.04s (cached) |
| | Ref (`ref`, `pythia-70m`) | 0.6102 | 0.8406 | 0.0594 | 0.0155 | 1m57s |
| | Blind MIA (`blind`, `tfidf`)** | 0.9891 | 0.0514 | 0.9432 | 0.7933 | 1.8s |
| Token distribution | Min-K% Prob (K=0.1) | 0.5954 | 0.9203 | 0.1370 | 0.0413 | 0.03s (cached) |
| | Min-K% Prob (K=0.2) | 0.6163 | 0.9152 | 0.1654 | 0.0465 | 0.02s (cached) |
| | Min-K% Prob (K=0.3) | 0.6168 | 0.8972 | 0.1654 | 0.0465 | 0.02s (cached) |
| | Min-K% Prob (K=0.5) | 0.6162 | 0.9075 | 0.1525 | 0.0568 | 0.02s (cached) |
| | Min-K% Prob (K=0.8) | 0.6135 | 0.9023 | 0.1447 | 0.0594 | 0.02s (cached) |
| | Min-K% Prob (K=1.0) | 0.6135 | 0.8972 | 0.1473 | 0.0646 | 0.02s (cached) |
| | Min-K%++ (`minkpp`, ratio=0.2) | 0.6557 | 0.8586 | 0.1757 | 0.0646 | 0.94s (cached) |
| | DC-PDD (`dcpdd`) | 0.5928 | 0.9126 | 0.0930 | 0.0310 | 26m02s (builds C4 cache) |
| | AECA (`aeca`) | 0.6104 | 0.9306 | 0.1628 | 0.0801 | 0.07s (cached) |
| | CAMIA (`camia`) | 0.5831 | 0.8946 | 0.0672 | 0.0129 | 0.85s (cached) |
| | SURP (`surp`, eps=4.0, k=100)* | 0.6263 | 0.9152 | 0.1550 | 0.0233 | 0.71s (cached) |
| Text alternation | Lowercase (`lower`) | 0.6096 | 0.9126 | 0.1059 | 0.0129 | 8.7s |
| | Neighbour (`neighbour`) | 0.5111 | 0.9537 | 0.0543 | 0.0181 | 14m38s |
| | PAC (`pac`) | 0.6569 | 0.8869 | 0.1628 | 0.1034 | 34.9s |
| | ReCaLL (`recall`) | 0.6879 | 0.8663 | 0.1809 | 0.0258 | 25.1s |
| | Con-ReCall (`conrecall`) | 0.7794 | 0.6761 | 0.2532 | 0.0388 | 50.6s |
| Black-box | SaMIA (`samia`) | 0.5655 | 0.9537 | 0.1085 | 0.0465 | 41m47s |

\* `surp` hyperparameters (`entropy_threshold=4.0, k=100.0`) were selected via grid search on the evaluation set following the SURP paper.

\*\* `blind` (`tfidf`) is a supervised dataset-shift diagnostic trained on ground-truth labels with zero LLM forward passes (not an attack on the model); its high AUROC reflects temporal/surface separability of WikiMIA rather than model memorization.

### Experimental Setup

- Hardware: NVIDIA L4 (24GB, GCE `g2-standard-16`)
- Runtime: `vllm==0.29.0` (`VLLM_USE_FLASHINFER_SAMPLER=0`)
- Model: `EleutherAI/pythia-2.8b` (with `EleutherAI/pythia-70m` as reference model for `ref`)
- Dataset: `swj0419/WikiMIA` (`text_length: 32`)
- Configuration: `config/pythia28b-exp.yaml` (`--seed 42`)

<details>
<summary>Historical Reference: LLaMA 30B (16-bit) on NVIDIA A100 80GB (Fast-MIA vs Transformers)</summary>

Below is the original performance comparison of Fast-MIA (left) and Transformers-based implementations (right) on `huggyllama/llama-30b` (16-bit), `swj0419/WikiMIA` (`text_length=32`), and NVIDIA A100 80GB (`config/llama30b-exp.yaml`).

| Type             | Method                  | AUC        | Inference time (ratio)       | FPR@95       | TPR@5       |
|------------------|-------------------------|------------|------------------------------|--------------|-------------|
| baseline         | LOSS                    | 69.4 / 69.4 | 12s / 57s (×4.75)            | 84.3 / 84.3  | 18.3 / 18.3 |
|                  | PPL/zlib                | 69.8 / 69.8 | 12s / 57s (×4.75)            | 80.2 / 80.2  | 14.5 / 14.5 |
|                  | Ref                     | 62.9 / 63.6 | 14s / 1m35s (×6.79)          | 87.4 / 85.9  | 8.3 / 10.3 |
| token distribution | Min-K% Prob (K=0.1)   | 67.1 / 67.2 | 12s / 57s (×4.75)            | 83.3 / 83.3  | 17.3 / 17.3 |
|                  | Min-K% Prob (K=0.2)     | 69.3 / 69.3 | 12s / 57s (×4.75)            | 82.3 / 82.3  | 22.0 / 22.0 |
|                  | Min-K% Prob (K=0.3)     | 70.1 / 70.1 | 12s / 57s (×4.75)            | 82.3 / 82.3  | 19.4 / 19.6 |
|                  | Min-K% Prob (K=0.5)     | 69.7 / 69.7 | 12s / 57s (×4.75)            | 82.5 / 82.5  | 18.1 / 18.1 |
|                  | Min-K% Prob (K=0.8)     | 69.5 / 69.5 | 12s / 57s (×4.75)            | 84.3 / 84.3  | 18.1 / 18.3 |
|                  | Min-K% Prob (K=1.0)     | 69.4 / 69.4 | 12s / 57s (×4.75)            | 84.3 / 84.3  | 18.3 / 18.3 |
|                  | DC-PDD                  | 67.4 / 67.4 | 12s / 57s (×4.75)            | 84.8 / 84.8  | 12.4 / 12.4 |
|                  | AECA                    | 68.9 / 68.9 | 12s / 57s (×4.75)            | 84.3 / 84.3  | 21.4 / 21.7 |
| text alternation | Lowercase               | 64.1 / 64.1 | 24s / 1m59s (×4.96)          | 83.5 / 83.8  | 11.6 / 11.6 |
|                  | Neighbour               | 57.7 / 56.7 | 21m24s / 1h25m55s (×4.01)     | 88.9 / 91.8  | 6.7 / 6.5 |
|                  | PAC                     | 73.4 / 73.4 | 1m13s / 6m24s (×5.26)        | 77.9 / 77.9  | 24.0 / 24.3 |
|                  | ReCaLL                  | 91.1 / 90.3 | 59s / 2m10s (×2.20)          | 27.2 / 34.7  | 48.6 / 48.8 |
|                  | Con-ReCall          | 94.8 / 96.1 | 1m51s / 3m30s (×1.89)        | 15.9 / 12.9  | 66.7 / 73.6 |
| black-box        | SaMIA               | 66.7 / 64.5 | 2h18m56s / 40h9m53s (×17.3)   | 90.5 / 90.7  | 15.2 / 15.5 |

</details>

## How to Add Methods

To implement a new MIA method, see the
[Adding Methods](https://nikkei.github.io/fast-mia/adding-methods/) guide.
It covers how to add a method class, register it in `MethodFactory`, add it to
YAML configuration files, and update tests and documentation.

If you are using an AI coding assistant that supports skills (such as Claude
Code or Codex), the `/add-mia-method` skill automates this from a paper URL:

```
/add-mia-method <paper-url> [github-url]
```

## Running on Google Cloud

You can submit GPU jobs to Google Compute Engine or TPU jobs to Cloud TPU VMs using the provided scripts. Both workflows provision an accelerator instance, run the evaluation, upload results to Google Cloud Storage, and stop the instance (preserving model and compilation caches for reuse).

```bash
# NVIDIA GPU (Compute Engine)
./gcp/submit_job.sh \
  --config config/llama30b-exp.yaml \
  --bucket gs://your-bucket/fast-mia-results \
  --zone ZONE \
  --machine-type a2-ultragpu-1g \
  --accelerator-type nvidia-a100-80gb

# Google Cloud TPU (v5e / v6e Trillium)
./gcp/submit_tpu_job.sh \
  --config config/tpu-sample.yaml \
  --bucket gs://your-bucket/fast-mia-results \
  --zone us-central1-b \
  --accelerator-type v6e-1
```

Please visit our [Running on Google Cloud](https://nikkei.github.io/fast-mia/google-cloud/) documentation for more details.

## How to contribute

To set up the development environment:

```bash
git clone https://github.com/Nikkei/fast-mia.git
cd fast-mia
make setup
```

This installs dev dependencies and registers pre-commit hooks (linting, formatting, tests) that run automatically on each commit.

If you have any questions, feel free to contact the [maintainers](https://github.com/Nikkei/fast-mia/blob/main/pyproject.toml#L8).

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

See [NOTICE](NOTICE) for information about third-party code and modifications.

## Reference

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

Preprint:

```
@misc{takahashi_ishihara_fastmia_arxiv,
  Author = {Hiromu Takahashi and Shotaro Ishihara},
  Title = {{Fast-MIA}: Efficient and Scalable Membership Inference for LLMs},
  Year = {2025},
  Eprint = {arXiv:2510.23074},
  URL = {https://arxiv.org/abs/2510.23074}
}
```
