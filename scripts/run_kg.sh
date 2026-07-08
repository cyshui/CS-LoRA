#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
QWEN_VL_MODEL="${QWEN_VL_MODEL:-}"
QWEN_EMBEDDING_MODEL="${QWEN_EMBEDDING_MODEL:-}"

cd "$PROJECT_ROOT"

run_step() {
    local label="$1"
    shift
    echo
    echo "=== $label ==="
    "$PYTHON_BIN" "$@"
}

# d_kg depends on these descriptions, so this step must always run first.
# Existing complete description files are skipped by describe_quality.py.
run_step "Generate quality descriptions" \
    "$PROJECT_ROOT/kg/describe_quality.py" \
    --model_name_or_path "$QWEN_VL_MODEL"

run_step "Generate visual-token KG probabilities" \
    "$PROJECT_ROOT/kg/kg.py" \
    --model_name_or_path "$QWEN_VL_MODEL"

run_step "Generate description KG probabilities" \
    "$PROJECT_ROOT/kg/d_kg.py" \
    --model_name_or_path "$QWEN_VL_MODEL"

run_step "Generate fixed-prompt mean-pooling KG probabilities" \
    "$PROJECT_ROOT/kg/i_kg.py" \
    --model_name_or_path "$QWEN_VL_MODEL"

run_step "Generate Qwen embedding KG probabilities" \
    "$PROJECT_ROOT/kg/qwen_eb_kg.py" \
    --model_name_or_path "$QWEN_EMBEDDING_MODEL"

run_step "Generate SCNN embedding KG probabilities" \
    "$PROJECT_ROOT/kg/scnn_kg.py"

echo
echo "All KG generation steps completed."
echo "KG caches: $PROJECT_ROOT/kg_outputs"
echo "KG JSON files: $PROJECT_ROOT/data/<dataset>/*_kg_probs.json"
