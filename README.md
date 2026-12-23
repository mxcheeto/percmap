# PerCMap

Official implementation of *Improving Hierarchical Representations of Vectorized HD Maps with Perspective Clues* (IEEE Robotics and Automation Letters, 2025).

The released checkpoint corresponds to **PerCMap\*** in Table I, trained on nuScenes for 24 epochs with ResNet-50 and 50 map queries.

| nuScenes val protocol | Pedestrian crossing AP | Divider AP | Boundary AP | mAP |
| --- | ---: | ---: | ---: | ---: |
| Coarse Chamfer (0.5, 1.0, 1.5 m) | 64.8 | 63.6 | 66.8 | 65.1 |
| Tight Chamfer (0.2, 0.5, 1.0 m) | 39.4 | 43.9 | 41.8 | 41.7 |

The paper reports 10.5 FPS.

## Environment

Set up the base environment, MMDetection3D, and the geometric kernel attention extension in the MapTRv2 checkout at `e03f097`. Its MMDetection3D includes the BEV pooling extensions used by PerCMap. [MapTRv2 installation guide](https://github.com/hustvl/MapTR/blob/e03f097abef19e1ba3fed5f471a8d80fbfa0a064/docs/install.md)

Install the PerCMap dependencies from the repository root. The wheel URL below matches PyTorch 1.9 and CUDA 11.1.

```bash
python -m pip install 'torch-scatter==2.0.8' \
  -f https://data.pyg.org/whl/torch-1.9.0+cu111.html
python -m pip install 'av2==0.2.1' 'yapf==0.33.0'
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Prepare nuScenes

Put nuScenes v1.0-trainval and the map expansion under `data/nuscenes/`, and unpack the CAN bus expansion under `data/can_bus/`. [nuScenes downloads](https://www.nuscenes.org/download)

```bash
python tools/prepare_nuscenes.py \
  --root-path ./data/nuscenes --out-dir ./data/nuscenes \
  --canbus ./data --version v1.0-trainval --extra-tag nuscenes
```

The converter writes `nuscenes_map_infos_temporalv2_train.pkl` and `nuscenes_map_infos_temporalv2_val.pkl`. Evaluation generates `nuscenes_map_anns_val.json` on first use. Run all commands from the repository root.

## Evaluate

Download `percmap_r50_nuscenes_24e.pth` from GitHub Releases and place it in `weights/`.

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/dist_test_map.sh \
  configs/percmap_r50_nuscenes_24e.py \
  weights/percmap_r50_nuscenes_24e.pth 1
```

For multiple GPUs, set `CUDA_VISIBLE_DEVICES` and pass the GPU count as the last argument. The coarse and tight scores are printed as `NuscMap_chamfer/mAP` and `NuscMap_chamfer_tight/mAP`.

## Train

Download `resnet50-19c8e357.pth` from [PyTorch](https://download.pytorch.org/models/resnet50-19c8e357.pth) and place it under `ckpts/` for initialization. The paper configuration uses eight GPUs and two samples per GPU.

```bash
bash tools/dist_train.sh configs/percmap_r50_nuscenes_24e.py 8 --seed 0
```

## Citation

```bibtex
@article{zhang2025improving,
  title={Improving Hierarchical Representations of Vectorized HD Maps with Perspective Clues},
  author={Zhang, Chi and Song, Qi and Li, Feifei and Li, Jie and Huang, Rui},
  journal={IEEE Robotics and Automation Letters},
  year={2025},
  publisher={IEEE}
}
```

## Acknowledgments

PerCMap is based on MapTRv2. [MapTRv2](https://github.com/hustvl/MapTR/tree/maptrv2)
