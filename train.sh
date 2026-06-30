#!/bin/bash
export PATH=/usr/local/cuda/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/root/miniconda3/envs/medsam2/bin/python

CUDA_DEVICES="0"
#CONFIG=configs/medsam2_2021_no_lora.yaml
#OUTPUT_PATH=./exp_log/medsam2_2021_no_lora
CONFIG=configs/medsam2_202116.yaml
OUTPUT_PATH=./exp_log/medsam2_202116

echo "  Config       : $CONFIG"
echo "  Output       : $OUTPUT_PATH"
echo "  GPUs         : $CUDA_DEVICES"

CUDA_VISIBLE_DEVICES=$CUDA_DEVICES python training/train.py \
    -c $CONFIG \
    --output-path $OUTPUT_PATH \
    --use-cluster 0 \
    --num-gpus 1 \
    --num-nodes 1

echo "train done"
