# MedSAM2

## 1. Activate environment

```bash
conda activate medsam2
```
Data is loaded from `data/Full_Images/train` and `data/Full_Images/val`.

## 2. Edit `train.sh`

Set `CONFIG` and `OUTPUT_PATH` depending on the run mode:

| Mode | CONFIG | OUTPUT_PATH |
|---|---|---|
| LoRA fine-tuning | `configs/medsam2_202116.yaml` | `./exp_log/medsam2_202116` |
| Full model | `configs/medsam2_2021_no_lora.yaml` | `./exp_log/medsam2_no_lora` |


## 3. Run training

```bash
bash train.sh
```

## 4. Run inference

```bash
python inference.py \
    --img_dir    data/Full_Images \
    --checkpoint exp_log/medsam2_202116/checkpoints/checkpoint.pt \
    --config     medsam2_202116.yaml \
    --result_dir results \
    --grid_cols  10
```

Loads `train/`, `val/`, and `test/` from `--img_dir` automatically.
Results are saved to `results/individual/{train,val,test}/` and grid images to `results/`.

## Demo app
run python app.py
