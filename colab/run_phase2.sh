#!/bin/bash
# Phase 2 on a Colab T4: fine-tune I-JEPA + scratch, pretrain MAE (same recipe), probe MAE, fine-tune MAE.
# Each step is skipped if its result already exists, so re-running continues where it stopped.
cd /content/jepa
D=/content/data/imagenette2-160
W=/content/work_dir
FT=$W/finetune
set -x
[ -f $FT/ijepa/result.json ]  || python finetune.py --init ijepa  --experiment_dir $W/ijepa_vits_t4 --path_to_data $D --out_dir $FT
[ -f $FT/random/result.json ] || python finetune.py --init random --experiment_dir $W/ijepa_vits_t4 --path_to_data $D --out_dir $FT
[ -f $W/mae_vits_t4/checkpoint_299/model.safetensors ] || python pretrain_mae.py --path_to_data $D --working_directory $W --experiment_name mae_vits_t4 --epochs 300
[ -f $W/mae_vits_t4/probe_results.json ] || python eval_probe.py --model_type mae --experiment_dir $W/mae_vits_t4 --path_to_data $D
[ -f $FT/mae/result.json ]    || python finetune.py --init mae    --experiment_dir $W/mae_vits_t4 --path_to_data $D --out_dir $FT
echo PHASE2_DONE
