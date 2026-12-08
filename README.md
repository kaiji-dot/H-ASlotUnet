# H-ASlotUNet

H-ASlotUNet (Heterogeneous-Aggregated Slot UNet) is a deterministic precipitation
nowcaster built on a U-Net backbone. The encoder generates multiple
heterogeneous slot feature maps that preserve spatial structure, and a
decoder-side slot aggregation module dynamically combines these slots through
a sigmoid gate. The model is validated on the public SEVIR dataset and a
private Shanghai NH radar dataset, outperforming leading baselines at high
reflectivity thresholds with fewer parameters than Transformer-based methods.

## Installation

```bash
pip install -r requirements.txt
```

## Data

SEVIR is publicly available at https://registry.opendata.aws/sevir/. Prepare the
  20 km VIL crops in the layout expected by `data/sevir_loader.py` (one directory
  per year, `sevir_<year>/`, containing the event sequences), then point
  `--data_dir` (or the `SEVIR_20KM_DIR` environment variable) to the root folder.
  The Shanghai radar dataset used in this study is available from the Harvard
  Dataverse repository (https://doi.org/10.7910/DVN/2GKMQJ).

## Training

```bash
python train.py --data_dir /path/to/sevir_20km --save_dir ./checkpoints
```

## Evaluation

```bash
python eval.py --ckpt ./checkpoints/best.pt --data_dir /path/to/sevir_20km
```

## Pretrained weights

Will be released together with the camera-ready version of the paper.

## Baselines

For RainFormer, SimVP, SmaAt-UNet and ConvLSTM, please refer to their official
repositories.

## Citation

```bibtex
@article{haslotunet,
  title={H-ASlotUNet: Heterogeneous and Aggregation Slot Attention for Precipitation Nowcasting},
  author={},
  journal={},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE).
