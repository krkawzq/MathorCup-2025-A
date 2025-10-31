set -e

python train_yolo11.py \
    --data datasets/container-damage-detection-drkt9/merged/data.yaml \
    --weights yolo11n.pt \
    --save_path  experiments/pretrain/drkt9.pt


python train_yolo11.py \
    --data datasets/container-damage-detection-full-ml8lf/merged/data.yaml \
    --weights experiments/pretrain/drkt9.pt \
    --save_path  experiments/pretrain/ml8lf.pt

python train_yolo11.py \
    --data datasets/container-damage-detection-uekkr-jqg9n/merged/data.yaml \
    --weights experiments/pretrain/drkt9.pt \
    --save_path  experiments/pretrain/jqg9n.pt

python train_yolo11.py \
    --data datasets/container-front-corner-detection-rdfpn/merged/data.yaml \
    --weights experiments/pretrain/drkt9.pt \
    --save_path  experiments/pretrain/rdfpn.pt