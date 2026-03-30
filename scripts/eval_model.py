import argparse
import time

import os
import sys

import numpy as np
from stable_baselines3 import PPO

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from car_rl.envs import CarEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()

    env = CarEnv(render_mode="human", max_steps=args.max_steps)
    model = PPO.load(args.model)

    obs, info = env.reset(seed=args.seed)
    done = False
    total = 0.0
    step = 0
    try:
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            # SB3 may output numpy scalar; ensure plain int.
            action = int(action)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            total += float(reward)
            step += 1
            if args.sleep > 0:
                time.sleep(args.sleep)
    finally:
        env.close()

    print(f"Finished: steps={step}, total_reward={total:.2f}, x={info.get('x'):.2f}")


if __name__ == "__main__":
    main()

