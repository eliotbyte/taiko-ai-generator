#!/bin/sh
# Night ablation, 12k steps each, same seed/val subset. Run from repo root.
set -x
C="docker compose run --rm train-gpu python workspace/slotnet/train.py --steps 12000 --eval-every 3000 --batch-size 32 --workers 6"
$C --run-name abl-base
$C --run-name abl-masked --masked
$C --run-name abl-masked-lvl-aug --masked --level --aug
