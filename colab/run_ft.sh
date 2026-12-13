#!/bin/bash
# Fine-tune the 360-epoch I-JEPA model (224px) on Imagenette with labels, 50 epochs.
cd /content/jepa
set -x
[ -f /content/work_dir/finetune/ijepa/result.json ] || python finetune.py --init ijepa \
    --experiment_dir /content/work_dir/ijepa_vits_224 --path_to_data /content/data/imagenette2-320 \
    --out_dir /content/work_dir/finetune
echo FT_DONE
