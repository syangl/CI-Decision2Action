#!/usr/bin/env bash
set -e

MODEL_ROOT="model"
DPO_BASE_MODEL_ROOT="data/llama_factory/exports"
ADAPTER_ROOT="data/llama_factory/lf_model"
TRAINING_METHOD="${TRAINING_METHOD:-sft}"

if [ "${TRAINING_METHOD}" != "sft" ] && [ "${TRAINING_METHOD}" != "dpo" ]; then
  echo "[Error] TRAINING_METHOD must be sft or dpo" >&2
  exit 2
fi

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=(
    "qwen3.5-9b"
    "gemma-3n-e4b-it"
    "llama-3.1-nemotron-nano-8b-v1"
  )
fi

for MODEL in "${MODELS[@]}"; do
  echo "CI flow evaluation: ${MODEL}"
  python3 src/exp_test/ci_flow_evaluation.py \
    --training_method "${TRAINING_METHOD}" \
    --models "${MODEL}" \
    --model_root "${MODEL_ROOT}" \
    --dpo_base_model_root "${DPO_BASE_MODEL_ROOT}" \
    --adapter_root "${ADAPTER_ROOT}" \
    --split all \
    --evaluation_mode all \
    --sample_count 500
done


# Candidate pool generation
python3 src/dataset_utils/common_pool_candidate/generate_ranking_candidate_pool.py


# Ranking prioritization pipeline
for MODEL in "${MODELS[@]}"; do
  echo "ranking prioritization: ${MODEL}"
  python3 src/exp_test/ranking_prioritization_eval.py \
    --training_method "${TRAINING_METHOD}" \
    --models "${MODEL}" \
    --model_root "${MODEL_ROOT}" \
    --dpo_base_model_root "${DPO_BASE_MODEL_ROOT}" \
    --adapter_root "${ADAPTER_ROOT}"
done


# CI flow evaluation and ranking prioritization plots and reports
python3 src/plot/plot_decision_score_distribution.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/build_ci_flow_evaluation_reports.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_ranking_prioritization_results.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_training_loss_curves.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_decision_action_input_relationships.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/export_ci_delta_ranking_summary.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
# Prompt-template robustness evaluation
python3 src/plot/evaluate_prompt_template_robustness.py \
  --mode all \
  --model_root "${MODEL_ROOT}" \
  --dpo_base_model_root "${DPO_BASE_MODEL_ROOT}" \
  --adapter_root "${ADAPTER_ROOT}"
# Export deny + RejectTransmission payload exposure cases
python3 src/plot/export_rejected_payload_exposure_cases.py
