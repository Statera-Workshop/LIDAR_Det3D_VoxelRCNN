"""pcd4.py - LiDAR 3D detection on KITTI with OpenPCDet, first-pass check (S-train); authors' models and configurations.

    python p4/pcd4.py --model prep             # ground-truth database for the copy-paste augmentation (CPU, once)
    python p4/pcd4.py --model pointpillars     # pointpillars second pvrcnn voxelrcnn
Official OpenPCDet KITTI configurations (road planes off: not available), short schedule: 20 epochs (pointpillars, second), 10 (pvrcnn,
voxelrcnn; official 80). KITTI_5k split, 5011 train / 2470 val scans. The rotated IoU of the evaluation runs on the CPU
(rotate_iou_cpu.py), the KITTI protocol is unchanged. Metric: Car 3D AP R40 at IoU 0.7, moderate.
Pass: training loss decreased and AP > 1 % (an untrained detector gives about 0).
"""
import argparse
import os
import re
import subprocess

from p4common import ROOT, finish, guarded, loss_decreased, make_run

R = ROOT / "ext" / "OpenPCDet"
CFG = {"pointpillars": ("pointpillar.yaml", 20, 8, "PointPillars (Lang et al. 2019)"), "second": ("second.yaml", 20, 8, "SECOND (Yan et al. 2018)"),
       "pvrcnn": ("pv_rcnn.yaml", 10, 4, "PV-RCNN (Shi et al. 2020)"), "voxelrcnn": ("voxel_rcnn_car.yaml", 10, 4, "Voxel R-CNN (Deng et al. 2021), Car only")}
PREP = """
import sys, yaml
sys.path.insert(0, "..")
from pathlib import Path
from easydict import EasyDict
import pcdet.datasets.kitti.kitti_dataset as K
K.Path = Path                      # this OpenPCDet version imports Path only when the file runs as a script
KittiDataset = K.KittiDataset
cfg = EasyDict(yaml.safe_load(open("cfgs/dataset_configs/kitti_dataset.yaml")))
root = Path("../data/kitti").resolve()
cfg.DATA_PATH = str(root)
d = KittiDataset(dataset_cfg=cfg, class_names=["Car", "Pedestrian", "Cyclist"], root_path=root, training=False)
d.set_split("train")
d.create_groundtruth_database(root / "kitti_infos_train.pkl", split="train")
"""


def call(args, log, env, hours):
    with open(log, "w") as f:
        return subprocess.call(["timeout", f"{hours}h", *args], cwd=R / "tools", stdout=f, stderr=subprocess.STDOUT, env=env)


def last(text):
    return ([ln for ln in text.splitlines() if ln.strip()] or ["?"])[-1][:220]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["prep", "pointpillars", "second", "pvrcnn", "voxelrcnn"])
    a = ap.parse_args()
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    if a.model == "prep":
        run = make_run("prep_p4pcd", "PREP", "prep", 120)

        def prep():
            py = (ROOT / "p4" / "pcd_env.txt").read_text().strip()
            log, db = run.dir / "prep.log", R / "data" / "kitti" / "kitti_dbinfos_train.pkl"
            if not db.exists():
                rc = call([py, "-c", PREP], log, env, 2)
                if rc or not db.exists():
                    return finish(run, "blocked", f"rc={rc}: {last(log.read_text(errors='replace'))}")
            return run.finish("pass", "written", "MB", round(db.stat().st_size / 1e6, 1), notes="ground-truth database")
        return guarded(run, "prep", prep)
    cfg, epochs, bs, note = CFG[a.model]
    run = make_run(f"pcd4_{a.model}", "P4_LIDAR", "S-train", 300)

    def go():
        py = (ROOT / "p4" / "pcd_env.txt").read_text().strip()
        log = run.dir / "train_eval.log"
        rc = call([py, "train.py", "--cfg_file", f"cfgs/kitti_models/{cfg}", "--epochs", str(epochs), "--batch_size", str(bs), "--workers", "8",
                   "--extra_tag", "p4", "--max_ckpt_save_num", "2", "--logger_iter_interval", "50"], log, env, 4.5)
        text = log.read_text(errors="replace")
        for i, v in enumerate(re.findall(r"Loss: ([\d.]+(?:e[-+]?\d+)?) ", text)):
            run.log(i, loss=float(v))
        ev = re.findall(r"Car AP_R40@0\.70, 0\.70, 0\.70:.*?3d\s+AP:([\d.]+), ([\d.]+), ([\d.]+)", text, re.S)
        if not ev:
            return finish(run, "blocked", f"no evaluation, rc={rc}: {last(text)}", notes=note)
        v = float(ev[-1][1])
        conv = loss_decreased(run)
        ok = conv and v > 1.0
        return finish(run, "pass" if ok else "fail", "converged, Car 3D AP above 1 %" if ok else
                      ("no loss decrease" if not conv else "Car 3D AP not above 1 %"),
                      "Car 3D AP R40 at IoU 0.7, moderate (%)", round(v, 2), 1.0,
                      f"{note}; OpenPCDet {cfg}, {epochs} epochs, batch {bs}, no road planes; easy / moderate / hard {' / '.join(ev[-1])}")
    guarded(run, note, go)


if __name__ == "__main__":
    main()
