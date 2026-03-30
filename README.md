# 2D Hill-Climb Car RL (Gymnasium + Pymunk + Pygame)

A minimal custom `gymnasium` environment inspired by Hill Climb Racing: a 2D car with suspension driving over smooth uneven terrain, trainable with Stable-Baselines3 (PPO).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### If `torch` download is huge (recommended CPU-only)

On many Linux setups, `pip install torch` may try to pull CUDA wheels. To force a smaller CPU-only install:

```bash
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install stable-baselines3==2.3.2
```

## Run (manual render)

```bash
python3 scripts/play_random.py
```

## Smoke test (no rendering)

```bash
python3 scripts/smoke_test_env.py
```

## Train (PPO)

```bash
python3 scripts/train_ppo.py
```

## Watch a trained model

After training writes `runs/ppo_car/best_model.zip`:

```bash
python3 scripts/eval_model.py --model runs/ppo_car/best_model.zip
```

## Notes

- Observation includes: body angle, linear velocity (x/y), angular velocity, and 7 forward “lidar” ray distances.
- Action space is **discrete**: `0=brake`, `1=coast`, `2=accelerate` (easy to train).
- Reward: forward progress minus small tilt penalty; big negative on flip/crash.
