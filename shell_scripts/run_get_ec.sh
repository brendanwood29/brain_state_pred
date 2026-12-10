#!/bin/bash


run_dir="./results/mamba_ccep-360_longer_val"

readarray -t files < <(find "$run_dir" -type f -name "config.yaml")

for config in "${files[@]}"; do
    echo "$config"
    path="$(dirname "$config")"
    if [[ ! -f "$path"/ecs/ec.csv && -f "$path"/models/final_model.pt ]]; then
        uv run evaluation/get_ec.py "$config" > /dev/null 2>&1
    fi

    if [[ ! -f "$path"/figures/ec_correlation_plot.png ]]; then
        uv run evaluation/eval_ec.py "$config" > /dev/null 2>&1
    fi
done | uvx tqdm --total "${#files[@]}" > /dev/null

# for config in "${files[@]}"; do
#     path="$(dirname "$config")"
#     if [[ ! -f "$path"/ecs/ec.csv && -f "$path"/models/final_model.pt ]]; then
#         uv run evaluation/get_ec.py "$config"
#     fi
#
#     if [[ ! -f "$path"/figures/ec_correlation_plot.png ]]; then
#         uv run evaluation/eval_ec.py "$config"
#     fi
# done
