#!/bin/bash
cd /root/CV-HW2-1
PY=/root/miniconda3/bin/python
ROOT=/root/CV-HW2-1

echo "=== Hyperparameter Experiments Start ==="
echo ""

# --- Baseline (lr=0.01, epochs=30) ---
echo "=== [1/6] Baseline (lr=0.01, epochs=30) ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/baseline --arch resnet18 --pretrained --epochs 30 --batch_size 32 --lr 0.01 --optimizer sgd --scheduler cosine --num_workers 4
echo "Baseline done."

# --- LR experiments (20 epochs) ---
for lr in 0.001 0.005 0.02; do
    echo ""
    echo "=== [LR=$lr] (20 epochs) ==="
    $PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_lr_$lr --arch resnet18 --pretrained --epochs 20 --batch_size 32 --lr $lr --optimizer sgd --scheduler cosine --num_workers 4
    echo "LR=$lr done."
done

# --- Epoch=15 ---
echo ""
echo "=== [5/6] Epochs=15 ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_epochs_15 --arch resnet18 --pretrained --epochs 15 --batch_size 32 --lr 0.01 --optimizer sgd --scheduler cosine --num_workers 4
echo "Epochs=15 done."

# --- Epoch=50 ---
echo ""
echo "=== [6/6] Epochs=50 ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_epochs_50 --arch resnet18 --pretrained --epochs 50 --batch_size 32 --lr 0.01 --optimizer sgd --scheduler cosine --num_workers 4
echo "Epochs=50 done."

echo ""
echo "=== ALL HYPERPARAMETER EXPERIMENTS COMPLETE ==="
