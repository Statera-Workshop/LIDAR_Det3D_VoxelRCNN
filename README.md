# LIDAR_Det3D_VoxelRCNN

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.detection` |
| Learning paradigm (method) | supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI object LiDAR, 5011 train / 2470 val scans |
| Verdict | **pass** - converged, Car 3D AP above 1 % |
| Metric | Car 3D AP R40 at IoU 0.7, moderate (%) = **88.76** (reference: chance / trivial baseline = 1.0) |
| Training loss, first 10 % → last 10 % | 1.70359 → 0.74913 |
| Compute | 0.538 GPU-h on one RTX 4090, seed 777 |

![training loss](results/curve.png)

## Notes

Voxel R-CNN (Deng et al. 2021), Car only; OpenPCDet voxel_rcnn_car.yaml, 10 epochs, batch 4, no road planes; easy / moderate / hard 96.1550 / 88.7566 / 86.1280; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/pcd4.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/pcd4.py --model voxelrcnn
python - <<'EOF'
import json; print(json.load(open("runs/pcd4_voxelrcnn/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
