import argparse
import os

import sys

# Allow running `python scripts/<name>.py` from the project root.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from car_rl.envs import CarEnv

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Missing training dependencies.\n\n"
        "You likely forgot to activate the venv, or you haven't installed SB3/torch.\n\n"
        "Fix (recommended):\n"
        "  source .venv/bin/activate\n"
        "  pip install -U pip\n"
        "  pip install stable-baselines3==2.3.2\n"
        "  # CPU-only torch (avoids huge CUDA downloads):\n"
        "  pip install --index-url https://download.pytorch.org/whl/cpu torch\n\n"
        "Then rerun:\n"
        "  python3 scripts/train_ppo.py\n"
    ) from e


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-dir", type=str, default="runs/ppo_car")
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    best_path = args.log_dir

    def make_env(seed_offset: int):
        def _init():
            return CarEnv(render_mode=None, seed=args.seed + seed_offset, max_steps=900)

        return _init

    # SB3 uses a VecEnv even for a single environment.
    train_env = DummyVecEnv([make_env(0)])
    eval_env = DummyVecEnv([make_env(10)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_path,
        log_path=os.path.join(args.log_dir, "eval_logs"),
        eval_freq=10_000,
        deterministic=True,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=1,
        seed=args.seed,
        n_steps=2048,
        batch_size=128,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        device="cpu",
    )

    model.learn(total_timesteps=args.timesteps, callback=eval_callback)

    model_path = os.path.join(args.log_dir, "final_model.zip")
    model.save(model_path)
    print(f"Saved: {model_path}")


if __name__ == "__main__":
    main()

