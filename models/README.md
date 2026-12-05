# models/

## Pretrained detector and pose model (not in git)

Too large for the repository (94 MB and 52 MB). Get them either way:

```bash
python scripts/download_weights.py   # from OpenMMLab, each file checked against a pinned SHA-256
```

or download them from this repository's **Releases** page and put them in this folder.

| File | What | Used by |
|---|---|---|
| `rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth` | RTMDet-m person detector (COCO + Objects365), OpenMMLab, Apache-2.0 | `02_detect_pose` |
| `rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth` | RTMPose-m 256x192, COCO-17 keypoints, OpenMMLab, Apache-2.0 | `02_detect_pose` |

## Trained move classifier (in git)

`stgcn/chunli/` holds the ST-GCN++ classifier trained by `notebooks/05_train_stgcn.ipynb`
(~6 MB, also attached to the Release):

| File | What |
|---|---|
| `stgcn/chunli/latest.txt` | name of the run that `05_classify`, `06_timeline` and `08_evaluate` use by default |
| `stgcn/chunli/<run>/best.pth` | model weights (PyTorch `state_dict`) of the best validation epoch |
| `stgcn/chunli/<run>/meta.json` | classes, window length, input type, event settings, start offset, validation metrics, and the SHA-256 of the `clips.csv` it was trained on |
| `stgcn/chunli/<run>/history.csv` | loss and accuracy per epoch |

Runs named `local-*` stay on your machine (ignored by git).
