#!/usr/bin/env bash
set -euo pipefail

methods=(
    cs_lora_lwf
    cs_lora
    cl_singlemr_lwf_kg
    cl_mutimr_kg
    joint_learning
    cl_er
    cs_lora_nodistill
    cs_lora_qwenembedding
    cs_lora_scnn
    cs_lora_disfid
    cs_lora_nolora
    cs_lora_r1000
    cs_lora_r200
    cs_lora_r600
    cs_lora_r800
    cs_lora_order2
    cs_lora_order3
    cs_lora_order4
    cs_lora_order5
    cs_lora_order6
    cl_er_order2
    cl_er_order3
    cl_er_order4
    cl_er_order5
    cl_er_order6
    cl_singlemr_kg
    cl_single
    cl_multi
    cl_multi_o
    cl_multi_sd
    single
    cl_mutimr_kg_order2
    cl_mutimr_kg_order3
    cl_mutimr_kg_order4
    cl_mutimr_kg_order5
    cl_mutimr_kg_order6
)

max_retries=3
retry_delay=30
attempt=1

while true; do
    if python scripts/train_eval.py --methods "${methods[@]}" "$@"; then
        echo "train_eval.py completed successfully."
        exit 0
    else
        exit_code=$?
    fi

    if (( exit_code >= 128 )); then
        echo "train_eval.py terminated abnormally due to a signal (exit code: ${exit_code})."
    else
        echo "train_eval.py terminated abnormally (exit code: ${exit_code})."
    fi

    if (( attempt >= max_retries )); then
        echo "Reached ${attempt} consecutive abnormal terminations. Exiting."
        exit "${exit_code}"
    fi

    echo "Retrying in ${retry_delay}s (attempt $((attempt + 1))/${max_retries})."
    sleep "${retry_delay}"
    ((attempt++))
done
