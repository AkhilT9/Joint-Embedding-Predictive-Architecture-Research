#!/bin/bash
# MAE baseline on a Colab T4: pretrain 300 epochs @160px (same recipe as I-JEPA stage 1), then probe.
# Each step is skipped if its result already exists, so re-running continues where it stopped.
cd /content/jepa
D=/content/data/imagenette2-160
W=/content/work_dir
set -x
[ -f $W/mae_vits/checkpoint_299/model.safetensors ] || python pretrain_mae.py --path_to_data $D --working_directory $W --experiment_name mae_vits --epochs 300
[ -f $W/mae_vits/probe_results.json ] || python eval_probe.py --model_type mae --experiment_dir $W/mae_vits --path_to_data $D --skip_random
echo MAE_DONE
