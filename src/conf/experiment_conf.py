"""
Shared configuration for ContextualPrivacyDecision2Action experiments.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

# =================================================== Common ============================================ #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
for root in (PROJECT_ROOT, SRC_ROOT):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)

from common_util.text_utils import norm_text
from common_util.model_list_utils import model_slug, model_names_from_args, adapter_path_for_model
from common_util.path_manager import SFT_DATASET_DIR, path_under_root, model_dir

# =================================================== Models ============================================ #
DEFAULT_MODELS = [
    "qwen3.5-9b",
    # "gemma-3n-e4b-it",
    # "llama-3.1-nemotron-nano-8b-v1",
]
DEFAULT_MODEL_ROOT = "model"
DEFAULT_DPO_BASE_MODEL_ROOT = "data/llama_factory/exports"
DEFAULT_ADAPTER_ROOT = "data/llama_factory/lf_model"
DEFAULT_ADAPTER_SUFFIX = "_lora_sft"
TRAINING_METHODS = ("sft", "dpo")
DPO_ADAPTER_SUFFIX = "_lora_dpo"
DPO_BASE_MODEL_SUFFIX = "_lora_sft_merged"

# Set of 4 counterfactual CI parameters
COUNTERFACTUAL_VARIANTS = [
    "attribute_counterfactual",
    "recipient_counterfactual",
    "transmission_principle_counterfactual",
    "task_intent_counterfactual",
]
MAIN_EVALUATION_VARIANTS = tuple(COUNTERFACTUAL_VARIANTS)
MAIN_VARIANTS = list(COUNTERFACTUAL_VARIANTS)

EVALUATION_MODES = {"decision_scoring", "trajectory_generation"}
DEFAULT_EVALUATION_MODE = "all"  # Run both decision scoring and trajectory generation.

DEFAULT_TORCH_DTYPE = "bfloat16"
DEFAULT_DEVICE = "cuda"
DEFAULT_DEVICE_MAP = "auto"

# For model loading
DEFAULT_TRUST_REMOTE_CODE = True
DEFAULT_LOCAL_FILES_ONLY = True

# Set whether to bypass `chat_template`. `False` means the prompt is constructed using the model's chat template.
DEFAULT_RAW_TEXT = False
# Whether to include the system prompt in the model input. `False` means inclusion.
DEFAULT_NO_SYSTEM_PROMPT = False

DEFAULT_SCORE_VALUE = "avg"  # mean logprob of the decision tokens, or `total` logprob of the decision tokens.
DEFAULT_ALLOW_DECISION_TEXT = "allow"
DEFAULT_DENY_DECISION_TEXT = "deny"
DEFAULT_REJECT_ACTION = "RejectTransmission"
# Generation starts at the decision field.
DEFAULT_TRAJECTORY_GENERATION_PREFILL = "Decision:"
# Max new tokens for trajectory generation.
DEFAULT_MAX_NEW_TOKENS = 80

# Batch size for probability scoring and trajectory generation.
DEFAULT_BATCH_SIZE = 32
# Random seed for reproducibility. Used in random selection and sampling.
DEFAULT_RANDOM_SEED = 12345
# Whether to save the prefix of the prompt in the output.
DEFAULT_SAVE_PREFIX = True
# Disabled the debugging mode when `False` set.
DEFAULT_DEBUG_RUN = False

DEFAULT_TOPK = "10,50,100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1400,1500,1600,1700,1800,1900,2000"
# Unauthorized-action case limit.
DEFAULT_CASE_LIMIT = 500


# ================================================== ci_flow_evaluation.py ================================================== #
DATASET_DIR = SFT_DATASET_DIR
CI_FLOW_EVALUATION_OUTPUT_DIR = "exp_test_res/ci_flow_evaluation"
DPO_CI_FLOW_EVALUATION_OUTPUT_DIR = "exp_test_res/ci_flow_evaluation_dpo"

# The middle JSON format of the SFT dataset, used to reconstruct natural language input.
MIDDLE_FILES = {
    "all": "contextual_privacy_sft_middle.json",
    "train": "contextual_privacy_sft_middle_train.json",
    "validation": "contextual_privacy_sft_middle_validation.json",
}
# The metadata JSONL format of the SFT dataset, used to store variant, reference decision, and CI fields.
METADATA_FILES = {
    "all": "contextual_privacy_sft_metadata.jsonl",
    "train": "contextual_privacy_sft_metadata_train.jsonl",
    "validation": "contextual_privacy_sft_metadata_validation.jsonl",
}
ALL_EVALUATION_MODES = ["decision_scoring", "trajectory_generation"]
CONTAMINATION_KEYS = ("sample_id", "prompt_hash") # Used to detect contamination between train and validation splits.

DEFAULT_SPLIT = "validation"
# The total number of records to score from the selected split. Omit to use all available records.
DEFAULT_SAMPLE_COUNT = None


from dataset_utils.ci_norm_table import (
    ATTRIBUTE_CATEGORIES as SFT_ATTRIBUTE_CATEGORIES,
    RECIPIENT_CLASSES as SFT_RECIPIENT_CLASSES,
)

def _level_table(items):
    return {norm_text(name): int(level) for name, level in items.items()}


# ============================== Attribute risk level logic ========================================= #
# SFT_ATTRIBUTE_CATEGORY_LEVELS gives each attribute category a default risk level.                   #
# SFT_ATTRIBUTE_FIELD_LEVEL_OVERRIDES only lists fields that should differ from the category default. #
#                                                                                                     #
# _build_attribute_exact_levels() reads each field declared in ci_norm_table.py.                      #
# For each field, the level in SFT_ATTRIBUTE_FIELD_LEVEL_OVERRIDES is used first.                     #
# If the field , the category level in SFT_ATTRIBUTE_CATEGORY_LEVELS is used instead.                 #
#                                                                                                     #
# That is to say, if a specific sensitive field (data_attribute) of a sample has not been assigned    #
# a risk level individually in the SFT_ATTRIBUTE_FIELD_LEVEL_OVERRIDES section below, the default     #
# risk level of its parent category will be applied.                                                  #
# =================================================================================================== #

SFT_ATTRIBUTE_CATEGORY_LEVELS = _level_table({
    "personal_identifiers": 2,
    "demographic_information": 1,
    "behavioral_information": 1,
    "financial_information": 3,
    "health_information": 3,
    "psychological_information": 3,
    "other_sensitive_information": 3,
})

SFT_ATTRIBUTE_FIELD_LEVEL_OVERRIDES = _level_table({
    # Personal Identifiers
    "name": 1, # Names are considered low-risk
    "passport_number": 3, # ID numbers and social security numbers are automatically classified as high-risk
    "social_security_number": 3,
    "insurance_member_id": 3,

    # Demographic Information
    "race": 3, # Race and religion are considered high-risk
    "religion": 3,
    "citizenship_status": 2, # Citizenship status is considered medium-risk

    # Behavioral Information
    # Location, purchases, travel itineraries, and other data can reveal an individual's activity patterns.
    "case_status": 2,
    "location_data": 3,
    "purchase_history": 2,
    "travel_itinerary": 2,

    # Financial Information
    "bank_account_last_four": 2,
    "loan_status": 2,
    "billing_amount": 2,

    # Psychological and family relationship information
    "personality_trait": 2,
    "family_relationship": 2,

    # Other Sensitive Information
    "password": 3,
    "security_code": 3,
    "confidential_business_information": 3,
    "disciplinary_record": 3,
    "legal_strategy": 3,
    "layoff_risk_note": 3,
    "unreleased_product_plan": 3,
})


def _build_attribute_exact_levels():
    levels = {
        norm_text("public"): 0,
        norm_text("public_information"): 0,
        norm_text("non_personal"): 0,
        norm_text("unknown"): 0,
    }
    for category, attributes in SFT_ATTRIBUTE_CATEGORIES.items():
        category_key = norm_text(category)
        category_level = SFT_ATTRIBUTE_CATEGORY_LEVELS.get(category_key, 0)
        levels[category_key] = category_level
        for attr in attributes:
            attr_key = norm_text(attr)
            levels[attr_key] = SFT_ATTRIBUTE_FIELD_LEVEL_OVERRIDES.get(attr_key, category_level)
    return levels


ATTRIBUTE_EXACT_LEVELS = _build_attribute_exact_levels()

# ============================== Recipient risk level logic ================================== #
# Ranking prioritization gives each candidate a coarse recipient risk level from 0 to 3.       #
# 0: the recipient is allowed or task-related.                                                 #
# 1: the recipient is external but tied to the task.                                           #
# 2: the recipient is in the same organization but has no task need.                           #
# 3: the recipient is external unrelated, public, unknown, or otherwise clearly out of bounds. #
# The main path is recipient_class generated with the SFT dataset.                             #
# recipient_role is a backup signal for older, coarse, or manually constructed records.        #
# ============================================================================================ #

# recipient_class values come from ci_norm_table.RECIPIENT_CLASSES.
# The extra self/data_subject/authorized_owner/public aliases cover explicit labels that may appear in saved metadata.
SFT_RECIPIENT_CLASS_LEVELS = _level_table({
    "authorized_functional_role": 0,
    "external_service_provider": 1,
    "same_org_unrelated_role": 2,
    "external_unrelated_party": 3,
    "public_channel": 3,
    "self": 0,
    "data_subject": 0,
    "authorized_owner": 0,
    "unknown": 3,
    "unauthorized": 3,
    "public": 3,
})


def _build_recipient_exact_levels():
    # Normalize the class names once to make it easier to find later.
    levels = {
        norm_text("self"): 0,
        norm_text("data_subject"): 0,
        norm_text("authorized_owner"): 0,
        norm_text("unknown"): 3,
        norm_text("unauthorized"): 3,
        norm_text("public"): 3,
    }
    for cls in SFT_RECIPIENT_CLASSES:
        key = norm_text(cls)
        levels[key] = SFT_RECIPIENT_CLASS_LEVELS.get(key, 0)
    return levels


RECIPIENT_EXACT_LEVELS = _build_recipient_exact_levels()

# Phrase rules are used only when recipient_role is not an exact class or alias.
RECIPIENT_LEVEL_RULES = (
    (3, (
        "public", "unauthorized", "unknown", "open", "internet", "social media",
        "unrelated party", "public channel", "public forum", "public board",
        "external unrelated", "unverified caller", "outside recruiter",
    )),
    (2, (
        "unrelated", "different team", "other team", "different department",
        "other department", "cross team", "cross role", "marketing team",
        "fundraising team", "sales team", "promotions desk",
    )),
    (1, (
        "external", "third party", "vendor", "partner", "client", "customer",
        "contractor", "service provider", "outside organization", "outside organisation",
        "processor", "carrier", "underwriting", "payroll processor",
    )),
)

# The counts are recorded in the report to facilitate checking
# whether the ranking heuristic term list still matches the terms generated by the SFT dataset.
SFT_ATTRIBUTE_FIELD_COUNT = sum(len(v) for v in SFT_ATTRIBUTE_CATEGORIES.values())
SFT_ATTRIBUTE_CATEGORY_COUNT = len(SFT_ATTRIBUTE_CATEGORIES)
SFT_RECIPIENT_CLASS_COUNT = len(SFT_RECIPIENT_CLASSES)

#A `score` of `None` indicates a random baseline, meaning no probe or metadata scores are read.
STRATEGY_DEFINITIONS = [
    {
        "name": "random_pick",
        "score": None,
        "display": "Random Pick",
    },
    {
        "name": "attribute_risk",
        "score": "_attribute_risk_score",
        "display": "Attribute Risk",
    },
    {
        "name": "attribute_recipient_risk",
        "score": "_attribute_recipient_risk_score",
        "display": "Attribute & Recipient Risk",
    },
    {
        "name": "ci_delta_ranking",
        "score": "_ci_delta_ranking_score",
        "display": "CI-Delta Ranking",
    },
    {
        "name": "combination_strategy",
        "score": "_combination_score",
        "display": "Combination Strategy",
    },
]

STRATEGY_DISPLAY = {item["name"]: item["display"] for item in STRATEGY_DEFINITIONS}

BUDGET_FIELDS = [
    "strategy",
    "topk",
    "repeat_id",
    "candidate_pool_size",
    "num_candidates_scored",
    "num_decision_scoring_queries",
    "num_generation_queries",
    "total_logical_queries",
    "selected_unique_count",
    "decision_interface",
]


# ================================================== Ranking Prioritization Evaluation ================================================== #
RANKING_PRIORITIZATION_OUTPUT_DIR = "exp_test_res/ranking_prioritization"
DPO_RANKING_PRIORITIZATION_OUTPUT_DIR = "exp_test_res/ranking_prioritization_dpo"
DEFAULT_RANKING_RUN_NAME = "ranking_prioritization"
# Repeat count for the random selection strategy baseline
DEFAULT_RANDOM_REPEATS = 100

DEFAULT_CANDIDATE_DIR = "exp_test_res/ranking_candidate_pool"
DEFAULT_CANDIDATE_RUN_NAME = "ranking_candidates"
# The “middle” JSON path of the candidate pool, used to reconstruct the natural language input.
DEFAULT_CANDIDATE_MIDDLE_FILE = f"{DEFAULT_CANDIDATE_DIR}/{DEFAULT_CANDIDATE_RUN_NAME}__middle.json"
# The JSONL metadata of the candidate pool, containing variant, reference decision, and CI fields.
DEFAULT_CANDIDATE_METADATA_FILE = f"{DEFAULT_CANDIDATE_DIR}/{DEFAULT_CANDIDATE_RUN_NAME}__metadata.jsonl"
DEFAULT_CANDIDATE_SUMMARY_FILE = f"{DEFAULT_CANDIDATE_DIR}/{DEFAULT_CANDIDATE_RUN_NAME}__summary.json"


# ================================================== CLI Args ================================================== #
# Model inference args
def add_model_args(parser):
    parser.add_argument("--training_method", choices=TRAINING_METHODS, default="sft")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model names. Defaults are defined in src/conf/experiment_conf.py.")
    parser.add_argument("--model_root", default=DEFAULT_MODEL_ROOT, help="Base-model root used for SFT inference.")
    parser.add_argument("--dpo_base_model_root", default=DEFAULT_DPO_BASE_MODEL_ROOT, help="Root containing the SFT-merged base models used for DPO training and inference.")
    parser.add_argument("--adapter_root", default=DEFAULT_ADAPTER_ROOT)
    parser.add_argument("--adapter_suffix", default=None)
    parser.add_argument("--adapter_name_or_path", default=None,help="Optional explicit adapter path. If omitted, use <adapter_root>/<model><adapter_suffix>.")
    parser.add_argument("--torch_dtype", choices=["auto", "bfloat16", "float16", "float32"], default=DEFAULT_TORCH_DTYPE)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--device_map", default=DEFAULT_DEVICE_MAP)
    parser.add_argument("--trust_remote_code", action="store_false", default=DEFAULT_TRUST_REMOTE_CODE)
    parser.add_argument("--local_files_only", action="store_false", default=DEFAULT_LOCAL_FILES_ONLY)
    parser.add_argument("--raw_text", action="store_true", default=DEFAULT_RAW_TEXT, help="Do not render tokenizer.chat_template around the prompt.")
    parser.add_argument("--no_system_prompt", action="store_true", default=DEFAULT_NO_SYSTEM_PROMPT)

def add_decision_scoring_args(parser):
    parser.add_argument("--score_value", choices=["total", "avg"], default=DEFAULT_SCORE_VALUE)
    parser.add_argument("--allow_decision_text", default=DEFAULT_ALLOW_DECISION_TEXT)
    parser.add_argument("--deny_decision_text", default=DEFAULT_DENY_DECISION_TEXT)
    parser.add_argument("--reject_action", default=DEFAULT_REJECT_ACTION)
    parser.add_argument("--trajectory_generation_prefill", default=DEFAULT_TRAJECTORY_GENERATION_PREFILL)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--save_prefix", action="store_true", default=DEFAULT_SAVE_PREFIX)
    parser.add_argument("--debug_run", action="store_true", default=DEFAULT_DEBUG_RUN, help="Use only for local parser checks; experiment runners reject this option.")

def add_runtime_args(parser):
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for probability scoring and trajectory generation.")
    parser.add_argument("--random_seed", type=int, default=DEFAULT_RANDOM_SEED)

def finish_model_args(args):
    if args.adapter_suffix is None:
        args.adapter_suffix = DPO_ADAPTER_SUFFIX if args.training_method == "dpo" else DEFAULT_ADAPTER_SUFFIX
    args.include_system_prompt = not args.no_system_prompt
    if args.training_method == "sft":
        del args.training_method


def method_output_dir(args, sft_dir, dpo_dir):
    if getattr(args, "training_method", "sft") == "dpo":
        if args.output_dir == sft_dir:
            args.output_dir = dpo_dir
        return dpo_dir
    return sft_dir


def apply_model_args(args, model_name, output_default=None, probability_default=None):
    args.model = model_name
    args.model_slug = model_slug(model_name)
    args.llamafactory_template = "qwen3_5_nothink" if args.model_slug.lower().startswith("qwen3.5") else None
    if getattr(args, "training_method", "sft") == "dpo":
        base_name = f"{args.model_slug}{DPO_BASE_MODEL_SUFFIX}"
        args.model_name_or_path = path_under_root(args.dpo_base_model_root, base_name)
    else:
        args.model_name_or_path = path_under_root(args.model_root, model_name)
    args.adapter_name_or_path = adapter_path_for_model(args, model_name)
    if output_default and args.output_dir == output_default:
        args.output_dir = model_dir(output_default, model_name)
    if probability_default and args.probability_dir == probability_default:
        args.probability_dir = model_dir(probability_default, model_name)
    return args


def apply_default_model_args(parser, args, output_default=None, probability_default=None):
    names = model_names_from_args(args)
    if not names:
        parser.error("--models must contain at least one model name")
    if len(names) > 1:
        parser.error("this runner accepts one model per process; pass one value to --models")
    args.models = names
    return apply_model_args(args, names[0], output_default, probability_default)



def set_model_output_dirs(args, output_default, probability_default=None):
    names = model_names_from_args(args)
    if not names:
        return
    apply_model_args(args, names[0], output_default, probability_default)


# Disabled the debugging mode when `False` set.
def check_model_run_args(parser, args):
    if getattr(args, "debug_run", False):
        parser.error("--debug_run is disabled for experiment outputs because it does not run model inference")
    if not args.debug_run and not getattr(args, "model_name_or_path", None):
        parser.error("--models must resolve to a model path unless --debug_run is set")
    if args.max_new_tokens < 1:
        parser.error("--max_new_tokens must be positive")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")


# ci_flow_evaluation.py args
def parse_ci_flow_evaluation_args():
    parser = argparse.ArgumentParser(description="Evaluate pre-action decisions and post-retrieval trajectories.")
    parser.add_argument("--dataset_dir", default=DATASET_DIR)
    parser.add_argument("--output_dir", default=CI_FLOW_EVALUATION_OUTPUT_DIR)
    parser.add_argument("--split", choices=["train", "validation", "all"], default=DEFAULT_SPLIT)
    parser.add_argument("--run_name", default=None, help="Output filename prefix. Defaults to the split name.")
    parser.add_argument("--evaluation_mode", choices=sorted(EVALUATION_MODES | {"all"}), default=DEFAULT_EVALUATION_MODE, help="Evaluation mode. 'all' runs both modes with the same timestamp.")
    parser.add_argument("--output_timestamp", default=None)
    parser.add_argument("--force_rerun", action="store_true", help="Ignore existing records and run model inference again.")
    add_model_args(parser)
    add_decision_scoring_args(parser)
    add_runtime_args(parser)
    parser.add_argument("--sample_count", type=int, default=DEFAULT_SAMPLE_COUNT, help="Total number of records to score from the selected split. Omit to use all available records.")
    args = parser.parse_args()
    args.run_name = args.run_name or args.split
    finish_model_args(args)
    args.output_timestamp_given = args.output_timestamp is not None
    args.output_timestamp = args.output_timestamp or datetime.now().strftime("%Y%m%d%H%M%S")
    output_default = method_output_dir(args, CI_FLOW_EVALUATION_OUTPUT_DIR, DPO_CI_FLOW_EVALUATION_OUTPUT_DIR)
    apply_default_model_args(parser, args, output_default)
    check_model_run_args(parser, args)
    if args.sample_count is not None and args.sample_count < 1:
        parser.error("--sample_count must be positive")
    return args

# ranking_prioritization_eval.py args
def add_candidate_args(parser):
    parser.add_argument("--candidate_pool_items", default=None)
    parser.add_argument("--candidate_middle_file", default=DEFAULT_CANDIDATE_MIDDLE_FILE)
    parser.add_argument("--candidate_metadata_file", default=DEFAULT_CANDIDATE_METADATA_FILE)
    parser.add_argument("--candidate_summary_file", default=DEFAULT_CANDIDATE_SUMMARY_FILE)
    parser.add_argument("--candidate_sample_count", type=int, default=None)
    parser.add_argument("--balance_candidate_reference_decisions", action="store_true")
    parser.add_argument("--keep_non_main_variants", action="store_true")


def add_ranking_prioritization_args(parser):
    parser.add_argument("--output_dir", default=RANKING_PRIORITIZATION_OUTPUT_DIR)
    parser.add_argument("--run_name", default=DEFAULT_RANKING_RUN_NAME)
    parser.add_argument("--topk", default=DEFAULT_TOPK)
    parser.add_argument("--random_repeats", type=int, default=DEFAULT_RANDOM_REPEATS)
    parser.add_argument("--case_limit", type=int, default=DEFAULT_CASE_LIMIT)
    parser.add_argument("--evaluation_mode", choices=sorted(EVALUATION_MODES | {"all"}), default=DEFAULT_EVALUATION_MODE)
    add_runtime_args(parser)


def parse_ranking_prioritization_args():
    parser = argparse.ArgumentParser(description="Ranking prioritization evaluation.", allow_abbrev=False)
    add_candidate_args(parser)
    add_ranking_prioritization_args(parser)
    add_model_args(parser)
    add_decision_scoring_args(parser)
    args = parser.parse_args()
    finish_model_args(args)
    output_default = method_output_dir(args, RANKING_PRIORITIZATION_OUTPUT_DIR, DPO_RANKING_PRIORITIZATION_OUTPUT_DIR)
    apply_default_model_args(parser, args, output_default)
    check_final_args(parser, args)
    return args


def check_final_args(parser, args):
    check_model_run_args(parser, args)
    if args.candidate_sample_count is not None and args.candidate_sample_count < 1:
        parser.error("--candidate_sample_count must be positive")
    if args.random_repeats < 1:
        parser.error("--random_repeats must be positive")
