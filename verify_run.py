import numpy as np
from env import SpaceXBoosterEnv


def run_check(episodes: int = 3, render: bool = True):
    env = SpaceXBoosterEnv(render_mode="human" if render else None)

    for ep in range(episodes):
        obs, _ = env.reset(seed=100 + ep)
        assert env.observation_space.contains(obs), f"Obs out of bounds: {obs}"

        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            # Gentle random action for sanity check
            action = env.action_space.sample() * 0.5
            obs, reward, terminated, truncated, _ = env.step(action)
            assert env.observation_space.contains(obs), f"Obs out of bounds mid-ep: {obs}"
            assert np.isfinite(obs).all() and np.isfinite(reward), "Non-finite value detected"

            total_reward += reward
            steps += 1
            done = terminated or truncated

        final_x, final_y, final_vx, final_vy, final_theta, _, final_fuel, _ = env.state
        print(
            f"Episode {ep + 1}: steps={steps}, total_reward={total_reward:.2f}, "
            f"end=({final_x:.1f}, {final_y:.1f}), vx={final_vx:.2f}, vy={final_vy:.2f}, "
            f"theta={np.degrees(final_theta):.1f} deg, fuel={final_fuel:.2f}"
        )

    env.close()


if __name__ == "__main__":
    run_check(episodes=3, render=True)