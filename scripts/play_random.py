import argparse
import time

import os
import sys
import numpy as np

# Allow running `python scripts/<name>.py` from the project root.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from car_rl.envs import CarEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional sleep per step")
    args = parser.parse_args()

    env = CarEnv(render_mode="human", max_steps=args.max_steps)
    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=ep)
            done = False
            total = 0.0
            step = 0
            while not done:
                action = int(env.action_space.sample())
                obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                total += float(reward)
                step += 1
                if args.sleep > 0:
                    time.sleep(args.sleep)
            print(f"Episode {ep}: steps={step}, total_reward={total:.2f}, x={info.get('x'):.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

