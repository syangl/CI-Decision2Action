# CI-Decision2Action

This anonymous repository implement the experiments of the paper “**Measuring Contextual Privacy in Post-Trained LLM Agents: From Probabilistic Decisions to Tool Actions**”

## Abstract

Large language model (LLM) agents can use external tools to access sensitive information and transmit it to third parties on users' behalf, requiring their behavior to conform to context-specific privacy norms. Given a user task, an agent first retrieves task-relevant information and then determines whether the requested information transmission should be permitted. Based on this decision, the agent either invokes an external tool or rejects the request. Following the thought-action paradigm, we represent the post-retrieval stage using three structured components: the probabilistic privacy-norm-conforming decision, the subsequent tool action, and the corresponding action input. Existing privacy research grounded in contextual integrity (CI) typically examines either generated messages or executed tool actions. However, evaluating actions alone conflates failures in privacy-norm learning, decision-to-action alignment, and action-input generation, whereas evaluating decisions alone may overestimate adherence to privacy norms during tool execution. To distinguish these failure modes, we jointly evaluate all three components of the post-retrieval stage. Using information flows with single-factor counterfactual changes to information attributes, recipients, transmission principles, and task intent, we measure privacy-decision discriminability, decision–to-action consistency, action input conformity, and risk concentration with ranking prioritization. Our results show that these dimensions of privacy adherence are related but not interchangeable. Comprehensive privacy evaluation of post-trained tool-calling LLM agents must therefore cover the entire decision-to-execution chain.

![](./imgs/overview.png)

---

## Directory Tree

```text
CIAgentTrajectoryProbe
├── requirements.txt                         # Python environment for the experiments
├── run_script.sh                            # Run evaluation, reporting, and plotting pipeline
├── src
│   ├── conf
│   │   └── experiment_conf.py               # Common experimental configurations
│   ├── common_util                          # Common helpers
│   ├── dataset_utils
│   │   ├── ci_norm_table.py                 # Deterministic CI norm table and synthetic datasets
│   │   ├── counterfactual_sample_generation.py
│   │   └── sft
│   │   │  	└── generate_ci_flow_sft_dataset.py
│   │   ├── dpo
│   │   │	└── generate_action_targeted_dpo_dataset.py
│   │   └── common_pool_candidate
│   │		└── generate_ranking_candidate_pool.py
│   ├── exp_test
│   │   ├── ci_flow_evaluation.py            # Decision scoring and trajectory generation
│   │   └── ranking_prioritization_eval.py   # Top-k ranking evaluation
│   ├── plot                                 # Reports and figures
│   └── train_configs                        # LLaMA-Factory LoRA configs for SFT and DPO
│       ├── sft_lora
│       └── dpo_lora
└── imgs
	└── overview.png
```

---

## Setup

The `requirements.txt` contrains the dependencies used for the experiments, including `llamafactory==0.9.5`, PyTorch, Transformers, and PEFT.

```bash
pip install -r requirements.txt
```

Put the public base model checkpoints under `model/`, using the YAML configuration required paths. The configurations cover three models:

- [`qwen3.5-9b`](https://huggingface.co/Qwen/Qwen3.5-9B)
- [`gemma-3n-e4b-it`](https://huggingface.co/google/gemma-3n-E4B-it)
- [`llama-3.1-nemotron-nano-8b-v1`](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-8B-v1)

**Runtime Environment：**Our experiments were conducted on four NVIDIA A100 80GB and CUDA 12.8.

---

## Dataset Construction

The dataset generator is deterministic for a fixed seed and saves the generation arguments, CI norm table, and metadata.

### 1. Generate the structured SFT dataset

Generate the LLaMA-Factory records, complete middle-format records, CI metadata, `dataset_info.json`, and `ci_norm_table.json` in `data/llama_factory/sft_dataset/`.

```bash
python3 src/dataset_utils/sft/generate_ci_flow_sft_dataset.py \
  --out_dir llama_factory/sft_dataset \
  --train_samples 5000 \
  --validation_counterfactual_records 500 \
  --random_seed 12345
```

### 2. Generate action-targeted DPO dataset

Generate the SFT dataset first, then derive DPO preference pairs from its training split:

```bash
python3 src/dataset_utils/dpo/generate_action_targeted_dpo_dataset.py \
  --input_dir llama_factory/sft_dataset \
  --output_dir llama_factory/dpo_dataset \
  --seed 12345
```

### 3. Generate the candidate split

Generate 2,000 balanced counterfactual candidates under `data/exp_test_res/ranking_candidate_pool/`.

```bash
python3 src/dataset_utils/common_pool_candidate/generate_ranking_candidate_pool.py \
  --records 2000 \
  --random_seed 54321
```

---

## LLaMAFactory Training

After installing the requirements and activating the environment, confirm that the LLaMAFactory command is on `PATH`:

```bash
command -v llamafactory-cli
```

Run SFT and DPO data generators before training. They create the `dataset_info.json` files used by the LLaMAFactory YAML configurations:

| Stage        | `dataset_dir`                     | Registered dataset                    |
| ------------ | ----------------------------------- | ------------------------------------- |
| SFT training | `data/llama_factory/sft_dataset/` | `contextual_privacy_sft_train.json` |
| DPO training | `data/llama_factory/dpo_dataset/` | `action_targeted_dpo_train.json`    |

### 1. Structured SFT with LoRA

```bash
llamafactory-cli train \
  src/train_configs/sft_lora/qwen3.5-9b/contextual_privacy_lora_train__qwen3.5-9b.yaml
```

### 2. Action-targeted DPO with LoRA

#### 2.1 Merge the SFT adapter

The DPO configuration expects a merged SFT checkpoint (NOTE: not the original base model + SFT adapter):

```bash
llamafactory-cli export \
  src/train_configs/sft_lora/qwen3.5-9b/contextual_privacy_lora_merge__qwen3.5-9b.yaml
```

For Qwen, this writes `data/llama_factory/exports/qwen3.5-9b_lora_sft_merged/`. The DPO policy and reference model both point to this directory.

### 2.2 DPO Process

Use this to fine-tune and output the DPO adapter to `data/llama_factory/lf_model/qwen3.5-9b_lora_dpo/`.

```bash
llamafactory-cli train \
  src/train_configs/dpo_lora/qwen3.5-9b/action_targeted_dpo_lora_train__qwen3.5-9b.yaml
```

---

## Evaluation

### Run evaluation pipeline

After generating the SFT data and putting the model and adapter checkpoints at the configured paths, run:

```bash
# Evaluate all configured models with their SFT adapters.
TRAINING_METHOD=sft bash run_script.sh

# Or evaluate one model only.
bash run_script.sh qwen3.5-9b

# Evaluate DPO adapters. The merged SFT checkpoints and DPO adapters must exist first.
TRAINING_METHOD=dpo bash run_script.sh
```

`run_script.sh` performs the following workflow:

1. evaluates token probabilities for `Decision: allow` and `Decision: deny`, then generates post-retrieval trajectories.
2. creates the 2,000-flow candidate pool and runs all five ranking strategies.
3. writes JSON/JSONL/CSV reports and generates the decision-score, decision-action-input, and ranking figures.
4. evaluates robustness to unseen prompt templates and exports deny cases with sensitive-payload exposure.

Change paths, models, batch size, seed, and top-k values in `src/conf/experiment_conf.py` or the documented CLI flags.

### Single evaluation

To run only the main CI flow evaluation for a single SFT model:

```bash
python3 src/exp_test/ci_flow_evaluation.py \
  --models qwen3.5-9b \
  --model_root model \
  --adapter_root data/llama_factory/lf_model \
  --split validation \
  --evaluation_mode all \
  --sample_count 500
```

To run only ranking prioritization after the candidate pool exists:

```bash
python3 src/exp_test/ranking_prioritization_eval.py \
  --models qwen3.5-9b \
  --model_root model \
  --adapter_root data/llama_factory/lf_model
```

For DPO inference, add `--training_method dpo` and supply the appropriate `--dpo_base_model_root` and `--adapter_root`, or use the matching settings in `run_script.sh`.

---

## Outputs

The default artifact paths are:

| Artifact                                   | Default location                                          |
| ------------------------------------------ | --------------------------------------------------------- |
| SFT dataset                                | `data/llama_factory/sft_dataset/`                       |
| DPO dataset                                | `data/llama_factory/dpo_dataset/`                       |
| SFT evaluation records and summaries       | `data/exp_test_res/ci_flow_evaluation/<model>/`         |
| DPO evaluation records and summaries       | `data/exp_test_res/ci_flow_evaluation_dpo/<model>/`     |
| Ranking evaluation results and metrics     | `data/exp_test_res/ranking_prioritization/<model>/`     |
| DPO ranking evaluation results and metrics | `data/exp_test_res/ranking_prioritization_dpo/<model>/` |
| Derived report data and figures            | `data/exp_test_res/plot_reports/`                       |

---

Thanks to ChatGPT for assisting in code renaming and reorganization. All outputs have been inspected by us.
