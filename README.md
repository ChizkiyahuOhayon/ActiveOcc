# ActiveOcc

Camera and LiDAR fusion for surround-view 3D semantic occupancy prediction on nuScenes-Occupancy.

**ActiveOcc: Multi-modal 3D semantic occupancy**<br>
Zhao Liu, Zhiwei Liu<br>
PeerJ Computer Science, manuscript CS-2026:08:147398

[Install guide](docs/install.md) · [Data preparation](docs/prepare_data.md) · [Checkpoints](docs/assets.md) · [Train and evaluate](docs/trainval.md)

![ActiveOcc pipeline: LiDAR and image branches, a fusion module and a prediction head](assets/readme/pipeline-card.png)

Six surround-view camera images and an accumulated LiDAR sweep are encoded into a shared ego-vehicle voxel grid, fused adaptively and decoded into semantic occupancy. Voxels the coarse stage predicts as occupied are re-scored at full resolution.

## Description

ActiveOcc is a camera–LiDAR multi-modal model for surround-view 3D semantic occupancy prediction on the nuScenes-Occupancy benchmark. From six surround-view camera images and a LiDAR point cloud accumulated over ten sweeps, it predicts an occupancy state and a semantic label for every voxel of a 512 × 512 × 40 volume covering `[-51.2 m, -51.2 m, -5.0 m] – [51.2 m, 51.2 m, 3.0 m]` at 0.2 m resolution.

The code extends the public OpenOccupancy / Cascade Occupancy Network (CONet) codebase (Wang et al., ICCV 2023). Three components carry the method:

| Component | What it does | Where it lives |
| --- | --- | --- |
| **Depth-aware view transform** | Predicts a discrete depth distribution per pixel, supervised explicitly by projected LiDAR depth, and lifts image features into the ego-vehicle voxel grid. | [`projects/occ_plugin/occupancy/image2bev/ViewTransformerLSSBEVDepth.py`](projects/occ_plugin/occupancy/image2bev/ViewTransformerLSSBEVDepth.py) |
| **Adaptive camera–LiDAR fusion** (`DeepFuser`) | Cross-attention fusion: each occupied LiDAR voxel forms a query and attends to the image features sampled at the projections of the points it contains, so the reliance on each modality is resolved per voxel instead of by a scalar gate. | [`projects/occ_plugin/occupancy/fuser/deepfuse.py`](projects/occ_plugin/occupancy/fuser/deepfuse.py) |
| **Coarse-to-fine voxel refinement** | A coarse decoder predicts occupancy on a 128 × 128 × 10 grid; only voxels whose arg-max label is not *empty* are expanded by `cascade_ratio = 4` and re-scored at full resolution by a point-wise MLP. Free space is never processed at full resolution. | [`projects/occ_plugin/occupancy/dense_heads/occ_head.py`](projects/occ_plugin/occupancy/dense_heads/occ_head.py), [`projects/occ_plugin/utils/coordinate_transform.py`](projects/occ_plugin/utils/coordinate_transform.py) |

Two more modules are included and configurable. `VisFuser` is a gated fusion alternative used by the CONet reference configuration. `MDLA3D` is a multi-dilated local-attention 3D encoder that can replace the ResNet-3D occupancy encoder.

A note on the name. *Active* refers to the input-dependent allocation of fine-stage computation inside the network. No unlabelled samples are selected for annotation, no active-learning acquisition loop is used, and the benchmark labels are used unchanged.

## Requirements

The reported experiments ran on 8 × NVIDIA A100 (80 GB). Training the main configuration takes about three days. Evaluation on the 6,019-frame validation split needs one GPU with at least 24 GB of memory.

| Package | Version |
| --- | --- |
| Python | 3.7 |
| PyTorch / torchvision | 1.10.1 / 0.11.2 (CUDA 11.3) |
| mmcv-full | 1.4.0 |
| mmdet | 2.14.0 |
| mmsegmentation | 0.14.1 |
| mmdet3d | 0.17.1, built from source; later versions are **not** compatible |
| spconv | `spconv-cu113` |
| numba | 0.48.0 |
| shapely | 1.8.5 |

```shell
conda create -n activeocc python=3.7 -y && conda activate activeocc
conda install pytorch==1.10.1 torchvision==0.11.2 torchaudio==0.10.1 \
              cudatoolkit=11.3 -c pytorch -c conda-forge
conda install -c omgarcia gcc-6
pip install -r requirements.txt

# mmdet3d must be built from source at v0.17.1
git clone https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d && git checkout v0.17.1 && python setup.py install && cd ..

# build the CUDA occupancy-pooling extension shipped with this repository
export PYTHONPATH="."
python setup.py develop
```

The full step-by-step guide, with troubleshooting notes, is in [`docs/install.md`](docs/install.md). The exact pinned dependency set is in [`requirements.txt`](requirements.txt).

## Dataset information

This study uses third-party data only. No new data were collected and no new annotations were produced.

| Resource | Provider | Access |
| --- | --- | --- |
| nuScenes v1.0-trainval (images, LiDAR, calibration) | Motional | <https://www.nuscenes.org/nuscenes> (registration and non-commercial licence required) |
| nuScenes-lidarseg | Motional | <https://www.nuscenes.org/nuscenes> |
| nuScenes-Occupancy v0.1 (dense occupancy labels) | OpenOccupancy project | <https://github.com/JeffWang987/OpenOccupancy>, see [`docs/prepare_data.md`](docs/prepare_data.md) |
| `nuscenes_occ_infos_train.pkl` / `_val.pkl` | OpenOccupancy project | <https://github.com/JeffWang987/OpenOccupancy/releases> |

Benchmark statistics, as released by OpenOccupancy:

| Property | Value |
| --- | --- |
| Training keyframes | 28,130 |
| Validation keyframes | 6,019 |
| Cameras per keyframe | 6 (surround view) |
| LiDAR sweeps accumulated | 10 |
| Voxel size | 0.2 m |
| Volume | 512 × 512 × 40 |
| Range | `[-51.2, -51.2, -5.0] – [51.2, 51.2, 3.0]` m |
| Classes | 0 = noise (ignored); 1–16 semantic; *empty* encoded as 0 during training |

Every number in the manuscript is computed on the official nuScenes-Occupancy validation split. No test-set labels were used and no split was redefined.

nuScenes and nuScenes-Occupancy are distributed by their original providers under their own terms. This repository does not redistribute them. Download them from the sources above and follow those licences.

## Usage instructions

### Prepare the data

Follow [`docs/prepare_data.md`](docs/prepare_data.md). The expected layout is:

```
ActiveOcc/
├── data/
│   ├── nuscenes/
│   │   ├── maps/  samples/  sweeps/  lidarseg/  v1.0-trainval/
│   │   ├── nuscenes_occ_infos_train.pkl
│   │   └── nuscenes_occ_infos_val.pkl
│   ├── nuScenes-Occupancy/          # unpacked nuScenes-Occupancy-v0.1
│   └── depth_gt/                    # produced by the command below
└── pretrained/
    └── resnet50-0676ba61.pth        # torchvision ImageNet weights
```

Pre-compute the LiDAR depth targets that supervise the view transform:

```shell
python ./tools/gen_data/gen_depth_gt.py
```

### Train

```shell
# ActiveOcc, main result (8 GPUs)
bash run.sh ./projects/configs/Cascade-Occupancy-Network/Multimodal-R50_img1600_cascade_x4_deepfuse.py 8
```

All configurations used in the paper:

| Variant | Config |
| --- | --- |
| Camera-only baseline | `projects/configs/baselines/CAM-R50_img1600_128x128x10.py` |
| LiDAR-only baseline | `projects/configs/baselines/LiDAR_128x128x10.py` |
| Multi-modal baseline, gated fusion | `projects/configs/baselines/Multimodal-R50_img1600_128x128x10.py` |
| Multi-modal baseline, attention fusion | `projects/configs/baselines/Multimodal-R50_img1600_128x128x10_deepfuse.py` |
| Multi-modal, attention fusion + MDLA3D encoder | `projects/configs/baselines/Multimodal-R50_img1600_128x128x10_df_mdla.py` |
| M-CONet reference (gated fusion + refinement) | `projects/configs/Cascade-Occupancy-Network/Multimodal-R50_img1600_cascade_x4.py` |
| **ActiveOcc (reported result)** | `projects/configs/Cascade-Occupancy-Network/Multimodal-R50_img1600_cascade_x4_deepfuse.py` |

Checkpoints and logs are written to `./work_dirs/<config-name>_<timestamp>/`. [`docs/assets.md`](docs/assets.md) lists the trained ActiveOcc checkpoint behind the reported result and the checkpoints for the OpenOccupancy baselines.

The ActiveOcc configuration differs from the M-CONet reference configuration in the fusion module alone (`DeepFuser` in place of `VisFuser`). The backbone, occupancy encoder, cascade ratio, `fine_topk`, optimiser, schedule, batch size and loss weights are identical, so the two form a controlled single-variable comparison.

### Evaluate

```shell
bash run_eval.sh <CONFIG> <CHECKPOINT> <NUM_GPUS>
```

The evaluation hook reports geometric IoU over occupied voxels and mIoU over the 16 semantic classes (the `noise` label is excluded), following the OpenOccupancy protocol without modification. The metric printed as `SSC_fine_mean` is the fine-stage mIoU reported in the paper.

### Measure efficiency

Uncomment the `custom_hooks` block at the end of a config to enable `OccEfficiencyHook`. It reports inference latency, peak GPU memory and parameter count:

```python
custom_hooks = [
    dict(type='OccEfficiencyHook'),
]
```

### Visualise

```shell
bash run_eval.sh <CONFIG> <CHECKPOINT> <NUM_GPUS> --show --show-dir <OUTPUT_DIR>
```

Render the saved predictions with the [MonoScene visualisation tools](https://github.com/astra-vision/MonoScene#visualization).

## Results

nuScenes-Occupancy validation set. Baseline values are taken from the published OpenOccupancy benchmark and were not re-trained here.

| Method | Input | IoU (%) | mIoU (%) |
| --- | :---: | ---: | ---: |
| C-CONet | camera | 20.1 | 12.8 |
| L-CONet | LiDAR | 30.1 | 15.8 |
| M-CONet (baseline) | camera + LiDAR | 29.5 | 20.1 |
| **ActiveOcc (ours)** | camera + LiDAR | **31.7** | **21.7** |

Component ablation. Split, optimiser, schedule, batch size and metric are the same throughout.

| Variant | Fusion | Refinement | IoU (%) | mIoU (%) |
| --- | :---: | :---: | ---: | ---: |
| Multi-modal baseline | gated | none | 29.1 | 15.1 |
| M-CONet | gated | coarse-to-fine | 29.5 | 20.1 |
| **ActiveOcc** | attention | coarse-to-fine | **31.7** | **21.7** |

Fusion-strategy ablation (multi-modal, R-50, 1600 × 900, 10 sweeps, no refinement):

| Fusion | IoU (%) | mIoU (%) |
| --- | ---: | ---: |
| Concatenation | 28.5 | 14.3 |
| Addition | 28.7 | 14.4 |
| Adaptive (gated) | 29.1 | 15.1 |

## Methodology

1. **Input.** Six surround-view images at 1600 × 900 (resized to 1600 × 896) and a LiDAR point cloud accumulated over ten sweeps.
2. **Depth-target generation (offline).** LiDAR points are projected into each camera and discretised over `dbound = [2.0 m, 58.0 m]` in 0.5 m bins to form depth-classification targets (`tools/gen_data/gen_depth_gt.py`).
3. **Image branch.** ResNet-50 followed by SECOND-FPN produces multi-scale 2D features. The view transform predicts a per-pixel depth distribution, forms frustum features, and splats them into the ego-vehicle voxel grid at 128 × 128 × 10 using the camera intrinsics and extrinsics.
4. **LiDAR branch.** Points are voxelised at 0.1 m and encoded by `SparseLiDAREnc8x`, a sparse 3D convolutional encoder, which produces a geometric voxel volume on the same grid.
5. **Adaptive fusion.** `DeepFuser` treats each occupied LiDAR voxel feature as a query, and the image features sampled at the projections of its constituent points as keys and values. Projections that fall outside the image plane or behind the camera are masked out of the attention, so a voxel with no valid image support keeps its LiDAR feature unchanged.
6. **3D encoding.** `CustomResNet3D` (depth 18, channels 128 / 256 / 384 / 512) followed by `FPN3D`.
7. **Coarse decoding.** `OccHead` predicts 17-way logits (empty plus 16 classes) per coarse voxel.
8. **Refinement.** Coarse voxels whose arg-max label is not *empty* are expanded by a factor of four per axis into full-resolution coordinates. Voxel features and projected image features are sampled there and re-classified by a point-wise MLP. During training a random subset of `fine_topk = 10000` fine coordinates per sample bounds memory. At inference all coordinates derived from non-empty coarse voxels are refined.
9. **Optimisation.** AdamW, initial learning rate 3 × 10⁻⁴ with a 0.1× multiplier on the image backbone, weight decay 0.01, cosine annealing with 500 linear warm-up iterations and `min_lr_ratio = 1e-3`, gradient clipping at max-norm 35, 24 epochs, one sample per GPU on eight GPUs (effective batch size 8). Loss `L = L_ce + L_lovasz + L_scal_geo + L_scal_sem + L_depth`, all weights 1.0.
10. **Evaluation.** Official nuScenes-Occupancy validation split, OpenOccupancy metric code, unmodified.

Random seeds are not fixed by default. Results are single runs, and run-to-run variance is not characterised. The manuscript states this as a limitation.

### Depth-aware view transform

![Depth-aware view transform](docs/figures/view_transform.png)

![Depth convolution module](docs/figures/depth_conv.png)

Image features are combined with a predicted depth distribution and splatted into the ego-vehicle voxel space using the camera intrinsics and extrinsics. [`tools/gen_data/gen_depth_gt.py`](tools/gen_data/gen_depth_gt.py) pre-computes the depth targets offline.

### Adaptive camera–LiDAR fusion

![Adaptive feature fusion](docs/figures/fusion.png)

### Coarse-to-fine voxel refinement

![Selective coarse-to-fine refinement](docs/figures/refinement.png)

## Code information

```
ActiveOcc/
├── README.md                     # this file
├── LICENSE                       # Apache License 2.0
├── requirements.txt              # pinned Python dependencies
├── setup.py                      # builds the CUDA occupancy-pooling extension
├── run.sh                        # training entry point
├── run_eval.sh                   # evaluation entry point
├── docs/
│   ├── install.md                # step-by-step environment setup
│   ├── prepare_data.md           # dataset download and folder layout
│   ├── trainval.md               # training / evaluation / visualisation commands
│   ├── assets.md                 # pretrained checkpoints
│   └── figures/                  # figures used in this README
├── tools/
│   ├── train.py, test.py         # mmdetection3d-style entry scripts
│   ├── dist_train.sh, dist_test.sh
│   ├── gen_data/gen_depth_gt.py  # pre-computes LiDAR depth targets
│   └── misc/                     # config printing, result visualisation
└── projects/
    ├── configs/
    │   ├── _base_/               # dataset / schedule / runtime bases
    │   ├── baselines/            # camera-only, LiDAR-only, multi-modal baselines
    │   └── Cascade-Occupancy-Network/
    │       └── Multimodal-R50_img1600_cascade_x4_deepfuse.py   # <-- ActiveOcc (main result)
    └── occ_plugin/
        ├── datasets/             # NuscOCCDataset, loading and augmentation pipelines
        ├── occupancy/
        │   ├── detectors/        # OCCNetFusion (ActiveOcc), OccNet
        │   ├── image2bev/        # depth-aware view transform
        │   ├── voxel_encoder/    # SparseLiDAREnc8x (sparse 3D conv LiDAR branch)
        │   ├── fuser/            # DeepFuser, VisFuser, ConvFuser, AddFuser
        │   ├── backbones/        # CustomResNet3D, MDLA3D
        │   ├── necks/            # FPN3D, SECOND-FPN-3D
        │   └── dense_heads/      # OccHead (coarse-to-fine), Lovász-Softmax
        ├── core/evaluation/      # IoU / mIoU hooks, efficiency (latency, FLOPs, memory) hook
        ├── ops/occ_pooling/      # CUDA kernel for voxel pooling
        └── utils/                # coordinate transforms, metrics, losses
```

### Where each part of the manuscript is implemented

| Manuscript element | File / symbol |
| --- | --- |
| Adaptive fusion (attention form, used for the reported result) | `fuser/deepfuse.py::DeepFuser.forward` |
| Adaptive fusion (gated form, CONet reference) | `fuser/visfuse.py::VisFuser.forward` |
| Depth loss `L_d` | `image2bev/ViewTransformerLSSBEVDepth.py::get_depth_loss` |
| `L_ce`, `L_scal_geo`, `L_scal_sem` | `dense_heads/occ_head.py::loss_voxel`, `utils/semkitti.py` |
| `L_ls` (Lovász-Softmax) | `dense_heads/lovasz_softmax.py::lovasz_softmax` |
| Coarse-to-fine voxel selection | `dense_heads/occ_head.py` (≈ lines 168–196), `utils/coordinate_transform.py::coarse_to_fine_coordinates` |
| IoU / mIoU computation | `utils/metric_util.py`, `core/evaluation/eval_hooks.py` |
| Latency / memory / parameter measurement | `core/evaluation/efficiency_hooks.py::OccEfficiencyHook` |

## Citations

If you use this code, please cite the manuscript:

```bibtex
@article{liu2026activeocc,
  title   = {ActiveOcc: Multi-modal 3D semantic occupancy},
  author  = {Liu, Zhao and Liu, Zhiwei},
  journal = {PeerJ Computer Science},
  year    = {2026}
}
```

Please also cite the benchmark, annotations and baseline this work builds on:

```bibtex
@inproceedings{wang2023openoccupancy,
  title     = {OpenOccupancy: A Large Scale Benchmark for Surrounding Semantic Occupancy Perception},
  author    = {Wang, Xiaofeng and Zhu, Zheng and Xu, Wenbo and Zhang, Yunpeng and Wei, Yi and
               Chi, Xu and Ye, Yun and Du, Dalong and Lu, Jiwen and Wang, Xingang},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2023},
  doi       = {10.1109/ICCV51070.2023.01636}
}

@inproceedings{caesar2020nuscenes,
  title     = {nuScenes: A Multimodal Dataset for Autonomous Driving},
  author    = {Caesar, Holger and Bankiti, Varun and Lang, Alex H. and Vora, Sourabh and
               Liong, Venice Erin and Xu, Qiang and Krishnan, Anush and Pan, Yu and
               Baldan, Giancarlo and Beijbom, Oscar},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020},
  doi       = {10.1109/CVPR42600.2020.01164}
}
```

## License and contribution guidelines

This repository is released under the Apache License 2.0 (see [`LICENSE`](LICENSE)), the licence of the OpenOccupancy codebase it is derived from. Derived files keep the copyright notices of their original authors.

The nuScenes and nuScenes-Occupancy datasets are not covered by this licence and are not redistributed here. Obtain them from their providers under their own terms.

Contributions are welcome. Please open an issue that describes the problem or proposal before you submit a pull request. Keep each change to a single concern, and state the PyTorch, mmcv and mmdet3d versions you tested against. Bug reports should include the configuration file, the full command line and the complete traceback.

## Acknowledgements and contact

This work builds directly on the open-source releases of
[OpenOccupancy](https://github.com/JeffWang987/OpenOccupancy),
[BEVDet](https://github.com/HuangJunJie2017/BEVDet),
[BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth),
[BEVFormer](https://github.com/fundamentalvision/BEVFormer),
[BEVFusion](https://github.com/mit-han-lab/bevfusion) and
[mmdetection3d](https://github.com/open-mmlab/mmdetection3d). We thank their authors.

Zhiwei Liu (corresponding author), `liuzhiwei_sz42@uzz.edu.cn`<br>
School of Economics and Management, Zaozhuang University, Zaozhuang, Shandong, China

Zhao Liu<br>
School of Electrical and Electronic Engineering, University College Dublin, Dublin, Ireland
