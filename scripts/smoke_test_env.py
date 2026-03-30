import os
import sys

import numpy as np

# Allow running `python scripts/<name>.py` from the project root.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from car_rl.envs import CarEnv


def main() -> None:
    env = CarEnv(render_mode=None, max_steps=200)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs), "Initial obs out of bounds"

    total = 0.0
    for _ in range(50):
        action = int(env.action_space.sample())
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(obs).all(), "Non-finite observation"
        total += float(reward)
        if terminated or truncated:
            break

    print(f"Smoke test OK: total_reward={total:.2f}, x={info.get('x'):.2f}")
    env.close()


if __name__ == "__main__":
    main()

