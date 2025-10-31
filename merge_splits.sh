#!/bin/bash

# 定义所有的 damage detection 数据集根目录（roboflow和merged将并存）
DATASETS=(
    "datasets/container-damage-detection-drkt9"
    "datasets/container-damage-detection-full-ml8lf"
    "datasets/container-damage-detection-uekkr-jqg9n"
)

# 遍历每个数据集
for DATASET in "${DATASETS[@]}"; do
    ROBOFLOW_DIR="$DATASET/roboflow"
    MERGED_DIR="$DATASET/merged"

    echo "Processing $DATASET..."

    mkdir -p "$MERGED_DIR/images"
    mkdir -p "$MERGED_DIR/labels"

    for SPLIT in train valid test; do
        if [ -d "$ROBOFLOW_DIR/$SPLIT/images" ]; then
            echo "  Copying $SPLIT images..."
            cp "$ROBOFLOW_DIR/$SPLIT/images/"* "$MERGED_DIR/images/" 2>/dev/null || true
        fi
        if [ -d "$ROBOFLOW_DIR/$SPLIT/labels" ]; then
            echo "  Copying $SPLIT labels..."
            cp "$ROBOFLOW_DIR/$SPLIT/labels/"* "$MERGED_DIR/labels/" 2>/dev/null || true
        fi
    done

    # 拷贝 data.yaml
    if [ -f "$ROBOFLOW_DIR/data.yaml" ]; then
        echo "  Copying data.yaml..."
        cp "$ROBOFLOW_DIR/data.yaml" "$MERGED_DIR/data.yaml"
    fi

    # 拷贝 README.roboflow.txt (兼容大小写)
    README_SRC=
    if [ -f "$ROBOFLOW_DIR/README.roboflow.txt" ]; then
        README_SRC="$ROBOFLOW_DIR/README.roboflow.txt"
    elif [ -f "$ROBOFLOW_DIR/readme.roboflow.txt" ]; then
        README_SRC="$ROBOFLOW_DIR/readme.roboflow.txt"
    fi

    if [ -n "$README_SRC" ]; then
        echo "  Copying $(basename "$README_SRC")..."
        cp "$README_SRC" "$MERGED_DIR/README.roboflow.txt"
    fi

    echo "Completed $DATASET"
    echo "---"
done

echo "All damage detection datasets merged successfully!"