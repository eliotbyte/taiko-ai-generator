# Docker

## Train (PyTorch + GPU)

All training and long GPU jobs run here, not with host Python. Kill: `docker compose kill train-gpu`.

```bash
docker compose build train-gpu
docker compose run --rm train-gpu python -c "import torch; print(torch.cuda.get_device_name(0))"
docker compose run --rm train-gpu python -m pytest workspace -q
```

## Beat tracking eval (Beat This!)

Runs on host too (`pip install beat-this`):

```bash
python workspace/variable_bpm_eval.py --backends beat_this --sample 50 --merge --seed 42
```
