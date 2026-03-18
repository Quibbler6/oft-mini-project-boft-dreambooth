# #!/bin/bash
# set -e

# export MODEL_NAME="runwayml/stable-diffusion-v1-5"
# export INSTANCE_DIR="/data/lishiyu/proj/oft_project/data/instance_dog"
# export CLASS_DIR="/data/lishiyu/proj/oft_project/data/class_dog"
# export OUTPUT_DIR="/data/lishiyu/proj/oft_project/outputs/boft_sd15_dog"
# export LOG_DIR="/data/lishiyu/proj/oft_project/outputs/tb"

# export INSTANCE_PROMPT="a photo of sks dog"
# export CLASS_PROMPT="a photo of dog"
# export VALIDATION_PROMPT="a photo of sks dog in the snow"

# cd /data/lishiyu/proj/peft/examples/boft_dreambooth

# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch train_dreambooth.py \
#   --pretrained_model_name_or_path=$MODEL_NAME \
#   --instance_data_dir=$INSTANCE_DIR \
#   --class_data_dir=$CLASS_DIR \
#   --output_dir=$OUTPUT_DIR \
#   --instance_prompt="$INSTANCE_PROMPT" \
#   --class_prompt="$CLASS_PROMPT" \
#   --validation_prompt="$VALIDATION_PROMPT" \
#   --with_prior_preservation \
#   --prior_loss_weight=1.0 \
#   --num_class_images=100 \
#   --resolution=512 \
#   --train_batch_size=1 \
#   --gradient_accumulation_steps=1 \
#   --learning_rate=1e-4 \
#   --lr_scheduler="constant" \
#   --lr_warmup_steps=0 \
#   --max_train_steps=400 \
#   --checkpointing_steps=100 \
#   --validation_steps=100 \
#   --num_dataloader_workers=2 \
#   --mixed_precision="no" \
#   --gradient_checkpointing \
#   --use_boft \
#   --boft_block_num=8 \
#   --boft_n_butterfly_factor=1 \
#   --boft_dropout=0.1 \
#   --boft_bias="boft_only" \
#   --logging_dir=$LOG_DIR \
#   --report_to="tensorboard"

#!/bin/bash
set -e

export CUDA_VISIBLE_DEVICES=0
export MODEL_NAME="runwayml/stable-diffusion-v1-5"
export INSTANCE_DIR="/data/lishiyu/proj/oft_project/data/instance_dog"
export CLASS_DIR="/data/lishiyu/proj/oft_project/data/class_dog"
export OUTPUT_DIR="/data/lishiyu/proj/oft_project/outputs/boft_sd15_dog"
export LOG_DIR="/data/lishiyu/proj/oft_project/outputs/tb"

export INSTANCE_PROMPT="a photo of sks dog"
export CLASS_PROMPT="a photo of dog"
export VALIDATION_PROMPT="a photo of sks dog in the snow"

cd /data/lishiyu/proj/peft/examples/boft_dreambooth

python train_dreambooth.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --class_data_dir=$CLASS_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="$INSTANCE_PROMPT" \
  --class_prompt="$CLASS_PROMPT" \
  --validation_prompt="$VALIDATION_PROMPT" \
  --with_prior_preservation \
  --prior_loss_weight=1.0 \
  --num_class_images=0 \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=400 \
  --checkpointing_steps=100 \
  --validation_steps=100 \
  --num_dataloader_workers=2 \
  --mixed_precision="no" \
  --gradient_checkpointing \
  --use_boft \
  --boft_block_num=8 \
  --boft_n_butterfly_factor=1 \
  --boft_dropout=0.1 \
  --boft_bias="boft_only" \
  --wandb_run_name="boft_dog" \
  --logging_dir=$LOG_DIR \
  --report_to="tensorboard"