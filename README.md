# GLDENet-Low-Light-Image-Enhancement

Official implementation of **GLDENet: Global-Local Degradation-aware Enhancement Network for Low-Light Image Enhancement**.

## Project Structure

```text
Items_GLDENet/
├── data/                   # Dataset loaders (LOLv1, LOLv2, SID, unpaired datasets)
├── dataset/                # Directory for placing downloaded datasets
├── model/                  # Network architecture (net.py)
├── pretrained_weights/     # Pretrained model checkpoints
│   ├── gldenet_v1.pth      # Pretrained on LOLv1
│   ├── gldenet_real.pth    # Pretrained on LOLv2-Real
│   ├── gldenet_syn.pth     # Pretrained on LOLv2-Synthetic
│   └── gldenet_sid.pth     # Pretrained on Sony-Total-Dark (SID)
├── scripts/                # Options, losses, schedulers, and utility scripts
├── train.py                # Training script
├── test.py                 # Inference script
└── measure.py              # Evaluation script (PSNR, SSIM, LPIPS, and GT-Mean metrics)
```

## Data Preparation

The datasets used in this project include:

- **LOLv1**: [Official Website](https://daooshee.github.io/BMVC2018website/)
- **LOLv2** (Real & Synthetic): [Baidu Pan](https://pan.baidu.com/s/17KTa-6GUUW22Q49D5DhhWw?pwd=yixu) (code: `yixu`) and [OneDrive](https://1drv.ms/u/c/2985db836826d183/EYPRJmiD24UggCmCAQAAAAABEbg62rx0FG21FwLQq0jzLg?e=Im12UA) (code: `yixu`)
- **DICM, LIME, MEF, NPE, VV**: [Baidu Pan](https://pan.baidu.com/s/1FZ5HWT30eghGuaAqqpJGaw?pwd=yixu) (code: `yixu`) and [OneDrive](https://1drv.ms/f/s!AoPRJmiD24UphBNGBbsDmSwppNPf?e=2yGImv) (code: `yixu`)
- **Sony-Total-Dark (SID)**: [Baidu Pan](https://pan.baidu.com/s/1mpbwVscbAfQJtkrrzBzJng?pwd=yixu) (code: `yixu`) and [OneDrive](https://1drv.ms/u/s!AoPRJmiD24UphAie9l0DuMN20PB7?e=Zc5DcA) (code: `yixu`)

After downloading, place the datasets under `./dataset/` (or update the dataset paths in `scripts/options.py`, `test.py`, and `measure.py` accordingly).

## Training

1. Configure the dataset paths (`--data_train_*`, `--data_val_*`, `--data_valgt_*`) in `scripts/options.py`.
2. Select **only one** target dataset flag in `scripts/options.py` by setting its `default` value to `True` (and all others to `False`):
   - **LOLv1**: `--lol_v1`
   - **LOLv2-Real**: `--lolv2_real`
   - **LOLv2-Synthetic**: `--lolv2_syn`
   - **Sony-Total-Dark (SID)**: `--SID`
