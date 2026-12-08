"""Watch a trained lander fly in the pygame window.

Usage:
    uv run python play.py                      # 5 episodes with the best checkpoint
    uv run python play.py --episodes 10 --seed 7
    uv run python play.py --checkpoint checkpoints/best_lander.pt
    uv run python play.py --episodes 100 --no-render   # fast success-rate check, no window
"""
import argparse

import numpy as np
import torch

from env import SpaceXBoosterEnv
from model import ActorCritic


def load_model(path: str):
    ckpt = torch.load(path, map_location="cpu")
    model = ActorCritic(obs_dim=ckpt["obs_dim"], act_dim=ckpt["act_dim"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    wind_scale = ckpt.get("wind_scale", 1.5)
    print(f"Loaded {path} (eval reward when saved: {ckpt['eval_reward']:.2f}, wind {wind_scale})")
    return model, wind_scale


def play(checkpoint: str, episodes: int, seed: int, render: bool, wind: float | None):
    model, trained_wind = load_model(checkpoint)
    wind_scale = trained_wind if wind is None else wind
    env = SpaceXBoosterEnv(render_mode="human" if render else None, wind_scale=wind_scale)
    landings = 0

    with torch.no_grad():
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            ep_reward = 0.0
            steps = 0

            while not done:
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                # Deterministic action: the actor's mean, no exploration noise
                action = model.actor(obs_t).squeeze(0).numpy()
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += reward
                steps += 1
                done = terminated or truncated

                if render and env.screen is None:  # window was closed
                    print("Window closed.")
                    return

            x, y, vx, vy, theta, omega, fuel, _ = env.state
            landed = (
                terminated
                and y <= 0.0
                and abs(x) <= env.pad_half_w
                and abs(theta) < 0.14
                and abs(vx) < 3.0
                and abs(vy) < 4.5
                and abs(omega) < 0.4
            )
            landings += int(landed)
            result = "LANDED" if landed else ("TIMEOUT" if truncated else "CRASHED")
            if render or episodes <= 20:
                print(
                    f"Episode {ep + 1}: {result:8s} | reward {ep_reward:7.2f} | "
                    f"steps {steps:4d} | x={x:6.1f} vx={vx:5.2f} vy={vy:5.2f} "
                    f"tilt={np.degrees(theta):5.1f}° fuel={fuel:.2f}"
                )

    env.close()
    print(f"Landings: {landings}/{episodes} ({100 * landings / episodes:.0f}%) with wind {wind_scale}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch the trained booster land.")
    parser.add_argument("--checkpoint", default="checkpoints/best_lander.pt")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-render", action="store_true", help="run without a window (fast)")
    parser.add_argument("--wind", type=float, default=None, help="override wind (default: the trained wind)")
    args = parser.parse_args()
    play(args.checkpoint, args.episodes, args.seed, not args.no_render, args.wind)
