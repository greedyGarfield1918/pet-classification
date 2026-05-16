#!/bin/bash
cd /root/CV-HW2-1
PY=/root/miniconda3/bin/python
ROOT=/root/CV-HW2-1

# Wait for any running baseline to finish
echo "Waiting for existing baseline training to finish..."
while ps aux | grep -v grep | grep "main.py.*baseline" > /dev/null 2>&1; do
    sleep 30
done
echo "Baseline complete. Starting remaining experiments..."

# LR=0.001 (20 epochs)
echo ""; echo "=== [LR=0.001] (20 epochs) ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_lr_0.001 --arch resnet18 --pretrained --epochs 20 --batch_size 32 --lr 0.001 --optimizer sgd --scheduler cosine --num_workers 4

# LR=0.005 (20 epochs)
echo ""; echo "=== [LR=0.005] (20 epochs) ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_lr_0.005 --arch resnet18 --pretrained --epochs 20 --batch_size 32 --lr 0.005 --optimizer sgd --scheduler cosine --num_workers 4

# LR=0.02 (20 epochs)
echo ""; echo "=== [LR=0.02] (20 epochs) ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_lr_0.02 --arch resnet18 --pretrained --epochs 20 --batch_size 32 --lr 0.02 --optimizer sgd --scheduler cosine --num_workers 4

# Epochs=15
echo ""; echo "=== [Epochs=15] ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_epochs_15 --arch resnet18 --pretrained --epochs 15 --batch_size 32 --lr 0.01 --optimizer sgd --scheduler cosine --num_workers 4

# Epochs=50
echo ""; echo "=== [Epochs=50] ==="
$PY main.py --root $ROOT --output_dir $ROOT/outputs/hp_epochs_50 --arch resnet18 --pretrained --epochs 50 --batch_size 32 --lr 0.01 --optimizer sgd --scheduler cosine --num_workers 4

echo ""; echo "=== ALL REMAINING EXPERIMENTS COMPLETE ==="
