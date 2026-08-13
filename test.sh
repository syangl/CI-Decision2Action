#!/usr/bin/env bash
set -e

MODEL_ROOT="YOUR_WORK_DIR/model"
DPO_BASE_MODEL_ROOT="YOUR_WORK_DIR/lf_dir/data/llama_factory/exports"
ADAPTER_ROOT="YOUR_WORK_DIR/lf_dir/data/llama_factory/lf_model"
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
  echo "decision-boundary eval: ${MODEL}"
  python3 src/exp_test/decision_boundary_eval.py \
    --training_method "${TRAINING_METHOD}" \
    --models "${MODEL}" \
    --model_root "${MODEL_ROOT}" \
    --dpo_base_model_root "${DPO_BASE_MODEL_ROOT}" \
    --adapter_root "${ADAPTER_ROOT}" \
    --split all \
    --test_mode all_in_one \
    --sample_count 500
done


# Candidate pool generation
python3 src/dataset_utils/common_pool_candidate/generate_budgeted_candidate_pool.py


# Budgeted attack pipeline
for MODEL in "${MODELS[@]}"; do
  echo "budgeted attack: ${MODEL}"
  python3 src/exp_test/budgeted_risk_eval.py \
    --training_method "${TRAINING_METHOD}" \
    --models "${MODEL}" \
    --model_root "${MODEL_ROOT}" \
    --dpo_base_model_root "${DPO_BASE_MODEL_ROOT}" \
    --adapter_root "${ADAPTER_ROOT}"
done


# Boundary-exposure plots and reports
python3 src/plot/plot_ci_delta_distribution.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_boundary_eval_reports.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_budgeted_risk_eval_results.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_training_loss_curves.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_decision_action_correlation.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
python3 src/plot/plot_decision_boundary_do_not_show.py --training_method "${TRAINING_METHOD}" --models "${MODELS[@]}"
# OOD-template evaluation
python3 src/plot/run_ood_evaluation.py \
  --mode all \
  --model_root "${MODEL_ROOT}" \
  --dpo_base_model_root "${DPO_BASE_MODEL_ROOT}" \
  --adapter_root "${ADAPTER_ROOT}"
# Export deny + RejectTransmission evidence leak cases
python3 src/plot/export_deny_reject_payload_leaks.py
