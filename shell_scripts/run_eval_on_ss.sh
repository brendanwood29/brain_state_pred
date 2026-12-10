#!/bin/bash


run_dir="./results/baseline_val_set"

readarray -t files < <(find "$run_dir" -type f -name "config.yaml")

for config in "${files[@]}"; do
    echo "$config"
    uv run evaluation/eval_on_ss.py "$config" > /dev/null 2>&1
    # uv run evaluation/eval_on_ss.py "$config"
# done
done | uvx tqdm --total "${#files[@]}" > /dev/null

