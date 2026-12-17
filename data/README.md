# Data

Features extracted from the 481 SCVD clips (gzipped CSV, one row per clip). `run_all.sh` unpacks them into the working folder.

`manifest.csv`: clip path, label, split, duration. `features.csv` / `features_30.csv`: 31 pose and optical-flow features. `embed_r3d18.csv`: frozen R3D-18 (512-d). `clip_emb.csv` / `clip_zs.csv`: CLIP ViT-L/14 embedding (768-d) and zero-shot scores. `crop_emb.csv` / `crop_zs.csv`: the same on person crops. `weapon_feats*.csv`: YOLO-World weapon scores.
