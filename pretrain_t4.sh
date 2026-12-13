# I-JEPA ViT-Small/16 on Imagenette (160px) for a single T4 (16 GB), fp16.
# ~23 s/epoch -> 300 epochs ~ 2 h.  Re-running resumes from the newest checkpoint.
#
# Data (run once):
#   mkdir -p /content/data && cd /content/data
#   wget -q https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz && tar xzf imagenette2-160.tgz

accelerate launch --num_processes 1 --num_machines 1 --mixed_precision fp16 --dynamo_backend no \
    pretrain.py \
    --experiment_name       "ijepa_vits_t4" \
    --wandb_run_name        "ijepa_vits_t4" \
    --path_to_data          "/content/data/imagenette2-160" \
    --working_directory     "/content/work_dir" \
    --epochs                300 \
    --warmup_epochs         15 \
    --save_checkpoint_interval 10 \
    --per_gpu_batch_size    256 \
    --num_workers           2 \
    --img_size              160 \
    --patch_size            16 \
    --encoder_embed_dim     384 \
    --encoder_depth         12 \
    --encoder_num_heads     6 \
    --predictor_embed_dim   192 \
    --predictor_depth       6 \
    --predictor_num_heads   6 \
    --start_lr              1e-4 \
    --learning_rate         5e-4 \
    --final_lr              1e-6 \
    --resume_from_checkpoint auto

# Evaluate (kNN + linear probe vs random init):
#   python eval_probe.py --experiment_dir /content/work_dir/ijepa_vits_t4 --path_to_data /content/data/imagenette2-160
