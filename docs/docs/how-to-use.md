# How to Use

This guide explains how to run the CLI and how to describe each section of the YAML configuration file.

## Run Fast-MIA

1. Create a configuration file (refer to `config/sample.yaml`)
2. Run the following command:

```bash
uv run --with 'vllm==0.29.0' python main.py --config config/your_own_configuration.yaml
```

**Note**: Let vLLM select the attention backend automatically. The old `VLLM_ATTENTION_BACKEND=XFORMERS` setting is no longer supported. For T4 GPUs, set `dtype: float16` in the YAML `model` block because T4 does not support bfloat16.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eOf6JSz6vPc7Im0tMw1Us04JxbAnXXx?usp=sharing)

### CLI Arguments

| Flag | Required | Default | Purpose |
|------|----------|---------|---------|
| `--config` | ✅ | – | Path to the YAML configuration file. |
| `--seed` | ❌ | `42` | Global seed passed to `random`, `torch`, `numpy`, and Python to make evaluations reproducible. |
| `--max-cache-size` | ❌ | `1000` | Maximum number of vLLM generations cached across methods; the default is sufficient for most runs. |
| `--detailed-report` | ❌ | Off | Generate detailed report with metadata, per-sample scores, and visualizations. |

## Configuration Files

All behavior is driven by a YAML file. Each top-level key toggles a different subsystem:

| Key | Purpose |
|-----|---------|
| `model` | Required. Parameters are directly forwarded to `vllm.LLM` (model, dtype, etc.). |
| `sampling_parameters` | Optional. Parameters are directly forwarded to `vllm.SamplingParams`. `prompt_logprobs` defaults to `0`, `max_tokens` defaults to `1`, `temperature` defaults to `0.0`, and `top_p` defaults to `1.0` when omitted. |
| `lora` | Optional. Parameters are directly forwarded to `vllm.lora.request.LoRARequest`. Omit when no adapter is needed. |
| `data` | Required. Specifies the dataset source, file format, column names, etc. |
| `methods` | Required. Ordered list of evaluation methods. Each entry declares a `type` and method-specific `params`. |
| `dataset_inference` | Optional. Configures two-sample and group-level statistical hypothesis tests (`enabled: false` by default). |
| `output_dir` | Optional. Directory where evaluation CSVs are stored (`./results` by default). |

### Example Configuration

Please refer to `config/sample.yaml` for a complete example configuration file.

### `model` Block

| Field | Required | Notes |
|-------|----------|-------|
| `model_id` | ✅ | The name or path of a HuggingFace Transformers model that `vllm.LLM` can load. (= model) |
| `quantization` | ❌ | Enables vLLM quantization for the model, for example `bitsandbytes`. Fast-MIA supports the same quantization methods as vLLM; see the [vLLM Quantization documentation](https://docs.vllm.ai/en/v0.29.0/features/quantization/) for the currently supported methods and hardware requirements. |
| Other keys | ❌ | Forwarded directly to `vllm.LLM`. Select params to fit the model onto your hardware, following the [vLLM.LLM API Reference](https://docs.vllm.ai/en/v0.29.0/api/vllm/index.html#vllm.LLM). |

Quantization can be configured in any model configuration block that is passed to vLLM, including the top-level `model` block and method-specific model blocks such as `methods[].params.reference_model`.

In vLLM 0.29.0, BitsAndBytes requires the official
[vllm-bnb-plugin](https://github.com/vllm-project/vllm-bnb-plugin).
Include it in the same `uv run` environment as vLLM; installing only the
`bitsandbytes` library does not register the quantization method:

```bash
uv run --with 'vllm==0.29.0' --with 'vllm-bnb-plugin==0.0.3' python main.py --config config/llama30b-exp-ref.yaml
```

The plugin automatically registers the quantization method and model loader.
Keep `quantization: "bitsandbytes"` for both models. If `VLLM_PLUGINS` is set,
its comma-separated allowlist must include `bitsandbytes` (or unset the variable
to enable automatic plugin discovery).

```yaml
model:
  model_id: "huggyllama/llama-30b"
  dtype: "bfloat16"
  quantization: "bitsandbytes"

methods:
  - type: "ref"
    params:
      reference_model:
        model_id: "huggyllama/llama-7b"
        dtype: "bfloat16"
        quantization: "bitsandbytes"
```

### `sampling_parameters` Block

Values are passed to `vllm.SamplingParams`. Select params following the [vLLM.SamplingParams API Reference](https://docs.vllm.ai/en/v0.29.0/api/vllm/index.html#vllm.SamplingParams). Fast-MIA automatically enforces `prompt_logprobs: 0`, `max_tokens: 1`, `temperature: 0.0`, and `top_p: 1.0` whenever the config omits those keys to ensure deterministic, efficient scoring, but you can override any of these defaults by explicitly setting them inside this block.

**Recommended defaults for deterministic scoring**

| Field | Purpose |
|-------|---------|
| `max_tokens` | Use `1` to request only the immediate next token; Fast-MIA defaults to this. |
| `prompt_logprobs` | Use `0` to get prompt text log-probabilities; Fast-MIA defaults to this. |
| `temperature` | Set to `0.0` for deterministic runs; Fast-MIA defaults to this. |
| `top_p` | Leave at `1.0` so determinism is governed solely by `temperature`; Fast-MIA defaults to this. |

### `lora` Block (Optional)

Values are passed to `vllm.lora.request.LoRARequest`. Select params following the [vLLM.lora.request.LoRARequest API Reference](https://docs.vllm.ai/en/v0.29.0/api/vllm/lora/request.html#vllm.lora.request.LoRARequest).

| Field | Purpose |
|-------|---------|
| `lora_name` | Human-readable adapter name (used in logs). |
| `lora_int_id` | Integer identifier that vLLM uses to cache the adapter. Use different IDs for simultaneous adapters. |
| `lora_path` | Filesystem path to the adapter weights. |

Omit the entire block if you evaluate the base model. When enabled, the adapter is transparently applied to all methods.

**Note**: If you enable LoRA, there is a known prompt-logprob bug (https://discuss.vllm.ai/t/bug-wrong-lora-mapping-during-prompt-logprobs-computing/500/2). Setting `sampling_parameters.prompt_logprobs` currently raises an error, so methods like `loss` or `mink` cannot run.

### `data` Block

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `data_path` | ✅ | – | Path to a local file, a Hugging Face dataset ID, or one of the dedicated benchmarks (`swj0419/WikiMIA` or `iamgroot42/mimir_{domain}_{ngram}`). |
| `format` | ❌ | `csv` | One of `csv`, `jsonl`, `json`, `parquet`, `huggingface`. |
| `dataset_config_name` | ❌ | `null` | Optional Hugging Face dataset configuration/subset name when `format: "huggingface"`. |
| `split` | ❌ | `"train"` | Hugging Face dataset split when `format: "huggingface"`. |
| `text_column` | ❌ | `text` | Column containing the raw text to probe. |
| `label_column` | ❌ | `label` | Column containing membership labels (`1` = member, `0` = non-member). Set to `null` to run in **unlabeled audit mode** (outputs per-sample MIA scores without ground-truth labels). |
| `text_length` | ❌ | `32` | Number of words kept from each sample. WikiMIA requires one of `32`, `64`, `128`, `256`; MIMIR requires `200`. |
| `space_delimited_language` | ❌ | `true` | Set to `false` for languages without whitespace like Japanese. |
| `include_text_in_scores` | ❌ | `false` | Audit mode only. Set to `true` to include the (truncated) `text` column in `detailed_scores.csv`; by default only `sample_id` and method scores are written. |

**Note**: If `space_delimited_language` is `false`, you must pre-process your text and insert spaces between words beforehand; Fast-MIA assumes the input is already space-separated and will simply strip the spaces back out during scoring.

#### Unlabeled Audit Mode (`label_column: null`)

When auditing an unlabeled corpus (e.g., checking suspect documents against a target LLM without ground-truth membership labels), set `label_column: null`:

```yaml
data:
  data_path: "./data/suspect_corpus.jsonl"
  format: "jsonl"
  text_column: "text"
  label_column: null
  text_length: 128
  include_text_in_scores: false  # optional; set true to include sample texts in detailed_scores.csv
```

In audit mode:
- Methods that require ground-truth labels (such as `conrecall`) are rejected at startup with a descriptive `ValueError`.
- `results.csv` reports score distribution statistics (`mean_score`, `std_score`, `min_score`, `median_score`, `max_score`).
- Per-sample scores are automatically written to `detailed_scores.csv` (with `sample_id` and per-method scores; set `data.include_text_in_scores: true` to also include the `text` column) even without `--detailed-report`.

#### Supported File Formats

| Format | Reader |
|--------|--------|
| `csv` | `pandas.read_csv(data_path)` |
| `jsonl` | `pandas.read_json(data_path, lines=True)` |
| `json` | `pandas.read_json(data_path)` |
| `parquet` | `pandas.read_parquet(data_path)` |
| `huggingface` | `datasets.load_dataset(data_path, dataset_config_name, split=split)` (plus dedicated WikiMIA/MIMIR loaders below). |

#### Supported Hugging Face Datasets

Any public or gated Hugging Face dataset can be loaded with `format: "huggingface"` by specifying `data_path`, optional `dataset_config_name`, `split` (defaults to `"train"`), `text_column`, and `label_column`. If `HUGGINGFACE_TOKEN` is set in `.env` or the environment, it is forwarded automatically.

In addition, two benchmark datasets have dedicated loaders:

- The [WikiMIA](https://huggingface.co/datasets/swj0419/WikiMIA) dataset is handled specially. If you set `data_path` to "swj0419/WikiMIA", it will be automatically recognized. For this dataset, the data corresponding to the specified text length (32, 64, 128, or 256) will be automatically loaded (e.g., "WikiMIA_length64").
- The [MIMIR](https://huggingface.co/datasets/iamgroot42/mimir) dataset is handled specially too. If you set `data_path` to "iamgroot42/mimir_{domain}_{ngram}", it will be automatically recognized. For this dataset, the data corresponding to the specified domain and ngram will be automatically loaded (e.g., "iamgroot42/mimir", "pile_cc", "ngram_7_0.2"). For `temporal_arxiv` (`ta`), monthly subsets (`2020_08`, `2021_01`, `2021_06`, `2022_01`, `2022_06`, `2023_01`, `2023_06`) are supported as either `iamgroot42/mimir_ta_2020_08` or `iamgroot42/mimir_ta_202008`.

**Note**: To use gated datasets or MIMIR, create a `.env` file in the project root directory with your Hugging Face token:

```
HUGGINGFACE_TOKEN=your_huggingface_token_here
```

Replace `your_huggingface_token_here` with your actual Hugging Face token. You can obtain a token from [Hugging Face Settings](https://huggingface.co/settings/tokens).

### `methods` Block

Declare any number of methods. Each entry looks like:

```yaml
- type: "method_name"
  name: "custom_display_name" # Optional: custom identifier when running the same method with multiple parameter sets
  params:
    # method-specific keys
```

If the same method type is declared multiple times without a custom `name`, Fast-MIA automatically disambiguates duplicate names using differing scalar parameters (or numeric suffixes `_1`, `_2`, ...).

Available method types and their parameters:

| Method Name | Description | Parameters |
|------|-------------|----------------|
| `loss` | Uses the model's loss | – |
| `zlib` | Uses the ratio of information content calculated by Zlib compression | – |
| `ref` | Uses the difference in loss between the target model and a reference model. It must be **last** in the `methods` list: releasing the reference model destroys the global vLLM parallel state, which breaks inference for methods that run after it. Fast-MIA raises a `ValueError` at startup if `ref` is not last. | `reference_model` (required. Model configuration for the reference model, same fields as the `model` block). |
| `blind` | Dataset-shift diagnostic baseline (https://github.com/ethz-spylab/Blind-MIA), **not an attack on the model**. Trains a supervised classifier on the ground-truth labels with zero LLM forward passes, so it may appear as "Best AUROC" in results tables; a high AUROC indicates that the benchmark splits are separable by surface/temporal artifacts (making the benchmark unreliable) rather than model memorization. Adapted for Fast-MIA's per-sample scoring via stratified K-fold out-of-fold word (1–2) + char (3–5) TF-IDF + L2 LogisticRegression (rather than reproducing the paper's `bag_of_words.py` word-only TF-IDF + GaussianNB over random 80/20 splits). | `features` (`"tfidf"`, default `"tfidf"`), `n_splits` (stratified CV folds, default `5`), `max_features` (max TF-IDF features per analyzer, default `5000`), `c` (LogisticRegression regularization `C`, default `1.0`), `seed` (CV shuffle seed, default `42`). |
| `mink` | https://github.com/swj0419/detect-pretrain-code | `ratio` (`0.0–1.0`, default `0.5`). |
| `minkpp` | Min-K%++ (https://github.com/zjysteven/mink-plus-plus). Standardizes each token's log-probability using position-wise expectation and standard deviation approximated from vLLM's top-K `prompt_logprobs` (automatically upgrades `prompt_logprobs` to `top_k` if lower). | `ratio` (`(0.0, 1.0]`, default `0.2`), `top_k` (number of top `prompt_logprobs` requested from vLLM, `>= 2`, default `20`; vLLM defaults `max_logprobs=20`, so values `> 20` require raising `model.max_logprobs`), `eps` (standard deviation floor, default `1e-6`). |
| `dcpdd` | https://github.com/zhang-wei-chao/DC-PDD | `file_num` (number of C4 text files, default `15`), `max_token_length` (max token length, default `1024`), `alpha` (upper bound of score, default `0.01`). |
| `aeca` | https://github.com/kecy03/AECA | `lambda_coef` (weight of the NLL volatility term subtracted from the spectral volatility, default `1.0`), `alpha` (Laplace smoothing for the reference token distribution, must be positive, default `1.0`), `file_num` (number of C4 text files, default `15`), `max_token_length` (max token length, default `1024`), `default_i_ref` (self-information assigned to token IDs outside the reference vocabulary, default `0.5`). Shares the C4 token count cache with `dcpdd` when `file_num` and `max_token_length` match. Scores are always computed at temperature `1.0`: the paper's `1.5` needs full-vocabulary logits, which vLLM's prompt logprobs do not expose, so tune `lambda_coef` rather than `sampling_parameters.temperature`. |
| `camia` | Context-Aware MIA (https://arxiv.org/abs/2409.13745). Inference-free variant (omits repetition signals that require extra forward passes) extracting token-diversity-calibrated loss (Eq. 2), fixed-threshold count above, count below mean (CBM), count below prefix mean (CBPM), trajectory slope, approximate entropy, and Lempel-Ziv complexity. Uses batch-wide empirical CDF with fixed orientations (rather than a 30% non-member reference holdout and data-driven sign selection), so `edgington` scores depend on evaluation batch composition and signals such as `slope` may need sign flipping per dataset. | `signal` (`"combined"`, `"calibrated_loss"`, `"count_above"`, `"cbm"`, `"cbpm"`, `"slope"`, `"approx_entropy"`, or `"lz_complexity"`, default `"combined"`), `aggregation` (`"edgington"` rank-CDF combination or `"linear"` unscaled single-sample sum fallback, default `"edgington"`), `diversity_calibration` (divide mean log-prob by token diversity ratio per Eq. 2, default `True`). |
| `surp` | Surprising Token Selection (https://arxiv.org/abs/2407.21248). Filters low-entropy positions (`H <= entropy_threshold`) and averages tokens below `L^k = min(L) + (k/100) * (max(L) - min(L))` (Eq. 2–4). Automatically upgrades `prompt_logprobs` to `top_k` when configured lower; estimates full-vocabulary Shannon entropy via the rank-constrained lower bound `-R * ln(min(R, p_K))` on the unobserved tail mass `R` (still a lower bound on full-vocabulary entropy because vLLM only exposes top-K logprobs). | `entropy_threshold` (absolute entropy upper bound `epsilon_e`, `>= 0.0`, default `2.0`), `k` (`(0.0, 100.0]`, default `20.0`), `top_k` (minimum top `prompt_logprobs` requested from vLLM, `>= 2`, default `20`; values `> 20` require setting `model.max_logprobs` >= `top_k`). |
| `lower` | Uses the ratio of loss after lowercasing the text | – |
| `neighbour` | https://github.com/justusmattern27/neighbour-mia | `search_model_id` (masked LM for neighbour generation, default `"bert-base-uncased"`), `num_neighbours` (number of single-word-replacement neighbours per text, default `100`), `dropout` (embedding dropout probability, default `0.7`), `top_k` (top candidate tokens per position, default `10`), `max_length` (max token length for the masked LM, default `512`), `batch_size` (number of masked positions evaluated per forward pass, default `32`), `pad_to_batch_size` (pad each text's final minibatch to `batch_size` to avoid XLA recompilation for the trailing batch dimension under `torch_xla`; sequence length still varies across texts, and under the default JAX-based `vllm-tpu` runtime without `torch_xla` the masked LM runs on CPU. Defaults to automatic on `xla` devices). |
| `pac` | https://github.com/yyy01/PAC | `alpha` (augmentation strength, default `0.3`), `N` (augmentations per sample, default `5`). |
| `recall` | https://github.com/ruoyuxie/recall | `num_shots` (number of prefix texts, default `10`), `pass_window` (skip max-length trimming, default `False`). |
| `conrecall` | https://github.com/WangCheng0116/CON-RECALL | Same as `recall` plus `gamma` (ratio of member prefixes loss, default `0.5`). |
| `samia` | https://github.com/nlp-titech/samia | `num_samples` (number of samples, default `5`), `prefix_ratio` (ratio of prefix, default `0.5`), `zlib` (Use Zlib, default `True`). |

### `output_dir`

Directory where CSV results are written. The folder is created if missing.

## Output Files

### Default Output

By default, Fast-MIA saves the following files in a timestamped folder:

```
results/
└── YYYYMMDD-HHMMSS/
    ├── config.yaml    # Copy of the configuration used
    ├── results.csv    # Summary metrics (AUROC, FPR@95, TPR@5, TPR@1) + per-method runtime & cache deltas
    └── report.txt     # Human-readable summary report
```

> **Note on `elapsed_seconds`:** Because the model output cache is shared across all methods, `elapsed_seconds` reflects wall-clock time in **execution order** rather than standalone compute cost per method. The first method that misses the cache (`cache_misses > 0`) pays for model inference, while subsequent methods that hit the cache (`cache_hits > 0`, e.g., `zlib` or `mink` after `loss`) only run post-processing.

## Detailed Report Mode

When you run with `--detailed-report`, Fast-MIA generates additional outputs for benchmarking and analysis:

```bash
uv run --with 'vllm==0.29.0' python main.py --config config/sample.yaml --detailed-report
```

### Output Structure

```
results/
└── YYYYMMDD-HHMMSS/           # Timestamped folder for each run
    ├── config.yaml            # Copy of the configuration used
    ├── results.csv            # Summary metrics (AUROC, FPR@95, TPR@5, TPR@1) + per-method runtime & cache deltas
    ├── detailed_scores.csv    # Per-sample scores for each method
    ├── metadata.json          # Execution metadata (JSON format)
    ├── metadata.yaml          # Execution metadata (YAML format)
    ├── report.txt             # Human-readable summary report
    └── figures/
        ├── roc_curves.png         # Linear ROC curves for all methods
        ├── roc_curves_log.png     # Log-scale ROC curves highlighting low-FPR regime
        ├── score_distributions.png # Score histograms (member vs non-member)
        └── metrics_comparison.png  # Bar chart comparing metrics
```

### Metadata Contents

The metadata files (`metadata.json` / `metadata.yaml`) include:

| Section | Contents |
|---------|----------|
| `experiment` | Start/end time, duration |
| `environment` | Python version, platform, hostname, accelerator (`cuda`, `tpu`, or `cpu`) |
| `git` | Commit hash, branch, dirty status |
| `model` | Model ID, parameters |
| `data` | Dataset path, format, sample counts |
| `sampling_parameters` | vLLM sampling configuration |
| `methods` | List of evaluated methods with parameters |
| `cache` | Cache hit/miss statistics |
| `method_stats` | Per-method execution time (`elapsed_seconds`, execution-order dependent due to shared cache) and cache hit/miss deltas |

### Detailed Scores

The `detailed_scores.csv` file contains per-sample scores:

```csv
label,loss,zlib,mink_0.2,recall
1,0.832,0.654,0.721,0.891
0,0.234,0.312,0.287,0.156
...
```

This allows for post-hoc analysis, custom visualizations, or statistical testing.

## Dataset Inference & Statistical Hypothesis Testing

Single-sample MIA often exhibits high variance at low FPR, whereas aggregating MIA scores across multiple chunks from a document, book, or dataset provides strong statistical evidence. Set `dataset_inference.enabled: true` (opt-in; `false` by default) to compute per-method two-sample statistical tests comparing member vs. non-member score distributions:

- **Welch's t-test** (`welch_p_value`): Unequal-variance two-sample t-test.
- **Mann-Whitney U test** (`mannwhitney_p_value`): Non-parametric rank test.
- **Permutation Test** (`permutation_p_value`): Monte Carlo permutation test on the difference in means.
- **Cohen's d** (`cohens_d`): Pooled-variance standardized effect size.

> **Interpretation Note (IID Assumption)**: Inspired by [Maini et al. (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e01519b47118e2f51aa643151350c905-Abstract-Conference.html), this feature provides a **per-method** two-sample variant (whereas Maini et al. aggregate multiple MIA features with a learned linear model before testing). Like the original paper, these tests assume the member (suspect) and non-member (reference) sets are drawn IID from the same underlying distribution; on benchmarks with a distribution shift between splits (e.g., temporal splits in WikiMIA), two-sample tests can reject the null hypothesis even when membership signal is weak.

### Group-Level Testing (`data.group_column`)

Specify `group_column` in `data` (e.g., `book_id`, `repo_name`, `domain`) to evaluate group-level hypothesis tests (`group_inference.csv`) with Holm-Bonferroni family-wise error correction (`holm_welch_p_value`). Both within-group paired comparisons and suspect-group vs. global non-member reference-pool comparisons are supported automatically; rows with missing group IDs are dropped with a warning.

### `dataset_inference` Block (Optional)

```yaml
data:
  data_path: "./data/book_chunks.csv"
  format: "csv"
  text_column: "text"
  label_column: "label"
  group_column: "book_id" # Optional group identifier

dataset_inference:
  enabled: true                   # Default: false (opt-in)
  alternative: "greater"          # "greater", "less", or "two-sided"
  n_permutations: 1000
  chunk_sizes: [2, 5, 10, 20, 50, 100]
  n_bootstrap: 50
  alpha: 0.05
  seed: 42
```

In `--detailed-report` mode, Fast-MIA also computes and writes `chunk_scaling.csv` and `figures/chunk_scaling.png`, showing how $-\log_{10}(p)$ and empirical detection power scale with the number of chunks $m$ (with a reference threshold line at the configured `alpha`).
