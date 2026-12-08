from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from env import SpaceXBoosterEnv
from model import ActorCritic

# Wind strength for training and evaluation. Start at 0; raise it once landings are reliable.
WIND_SCALE = 0.0
SEED = 42

def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_value: float,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
):
    """
    Compute Generalized Advantage Estimation (GAE) and value targets (returns).
    All input 1D arrays have length T (rollout_steps).
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(T)):
        if t == T - 1:
            next_non_terminal = 1.0 - float(dones[t])
            next_val = next_value
        else:
            next_non_terminal = 1.0 - float(dones[t])
            next_val = values[t + 1]

        # TD error: r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns

def evaluate_policy(model: ActorCritic, device: torch.device, episodes: int = 20):
    """Run deterministic evaluation episodes (using actor mean directly)."""
    eval_env = SpaceXBoosterEnv(render_mode=None, wind_scale=WIND_SCALE)
    model.eval()
    total_rewards = []
    landings = 0

    with torch.no_grad():
        for ep in range(episodes):
            obs, _ = eval_env.reset(seed=1000 + ep)
            done = False
            ep_rew = 0.0

            while not done:
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                # Deterministic action = mean output of actor network
                action_t = model.actor(obs_t).squeeze(0)
                obs, reward, terminated, truncated, _ = eval_env.step(action_t.cpu().numpy())
                ep_rew += reward
                done = terminated or truncated

                if terminated and eval_env.state[1] <= 0.0:
                    x, _, vx, vy, theta, omega, _, _ = eval_env.state
                    if (
                        abs(x) <= eval_env.pad_half_w
                        and abs(theta) < 0.14
                        and abs(vx) < 3.0
                        and abs(vy) < 4.5
                        and abs(omega) < 0.4
                    ):
                        landings += 1

            total_rewards.append(ep_rew)

    eval_env.close()
    model.train()
    return float(np.mean(total_rewards)), landings, episodes

def train():
    # Hyperparameters
    total_updates = 1500
    rollout_steps = 2048
    minibatch_size = 128
    update_epochs = 10

    gamma = 0.999
    gae_lambda = 0.95
    clip_eps = 0.2
    lr = 3e-4
    vf_coef = 0.5
    ent_coef = 0.01
    max_grad_norm = 0.5

    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = SpaceXBoosterEnv(render_mode=None, wind_scale=WIND_SCALE)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    best_eval_reward = -float("inf")
    best_score = (-1, -float("inf"))  # (landings, eval reward): landings matter most

    obs, _ = env.reset(seed=SEED)
    ep_reward = 0.0
    completed_ep_rewards = []

    for update in range(1, total_updates + 1):
        # Linearly decay learning rate from lr to 0 over training (smaller steps later = more stable)
        optimizer.param_groups[0]["lr"] = lr * (1.0 - (update - 1) / total_updates)

        # Storage buffers for one rollout batch
        obs_buf = np.zeros((rollout_steps, obs_dim), dtype=np.float32)
        act_buf = np.zeros((rollout_steps, act_dim), dtype=np.float32)
        logp_buf = np.zeros(rollout_steps, dtype=np.float32)
        rew_buf = np.zeros(rollout_steps, dtype=np.float32)
        done_buf = np.zeros(rollout_steps, dtype=np.float32)
        val_buf = np.zeros(rollout_steps, dtype=np.float32)

        # 1. Collect experience without building autograd graphs
        model.eval()
        with torch.no_grad():
            for step in range(rollout_steps):
                obs_buf[step] = obs
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action_t, log_prob_t, _, value_t = model.get_action_and_value(obs_t)

                action_np = action_t.squeeze(0).cpu().numpy()
                next_obs, reward, terminated, truncated, _ = env.step(action_np)
                done = terminated or truncated

                act_buf[step] = action_np
                logp_buf[step] = float(log_prob_t.item())
                rew_buf[step] = float(reward)
                done_buf[step] = float(done)
                val_buf[step] = float(value_t.item())

                obs = next_obs
                ep_reward += reward

                if done:
                    completed_ep_rewards.append(ep_reward)
                    ep_reward = 0.0
                    obs, _ = env.reset()

            # Bootstrap value for the state after the final rollout step
            next_obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            next_value = float(model.get_value(next_obs_t).item())

        # 2. Compute GAE advantages and returns
        advantages, returns = compute_gae(
            rewards=rew_buf,
            values=val_buf,
            dones=done_buf,
            next_value=next_value,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        # Normalize advantages for stable gradient updates (mean=0, std=1)
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert rollout arrays to PyTorch tensors
        b_obs = torch.tensor(obs_buf, dtype=torch.float32, device=device)
        b_act = torch.tensor(act_buf, dtype=torch.float32, device=device)
        b_old_logp = torch.tensor(logp_buf, dtype=torch.float32, device=device)
        b_adv = torch.tensor(adv_norm, dtype=torch.float32, device=device)
        b_ret = torch.tensor(returns, dtype=torch.float32, device=device)

        # 3. PPO optimization over multiple epochs and shuffled minibatches
        model.train()
        for _ in range(update_epochs):
            indices = torch.randperm(rollout_steps, device=device)

            for start in range(0, rollout_steps, minibatch_size):
                mb_idx = indices[start : start + minibatch_size]

                _, new_logp, entropy, new_val = model.get_action_and_value(
                    b_obs[mb_idx], action=b_act[mb_idx]
                )

                # Probability ratio r_t(theta) = pi_theta(a|s) / pi_old(a|s)
                ratio = torch.exp(new_logp - b_old_logp[mb_idx])

                # Clipped surrogate objective
                surr1 = ratio * b_adv[mb_idx]
                surr2 = (
                    torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[mb_idx]
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                # Critic value function loss (MSE)
                value_loss = nn.functional.mse_loss(new_val, b_ret[mb_idx])

                # Entropy bonus encourages exploration so policy doesn't collapse too early
                entropy_loss = -entropy.mean()

                loss = policy_loss + vf_coef * value_loss + ent_coef * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        # 4. Logging & checkpointing
        if update % 10 == 0 or update == 1:
            mean_train_rew = (
                float(np.mean(completed_ep_rewards[-20:]))
                if completed_ep_rewards
                else float("nan")
            )
            eval_rew, landings, total_eval = evaluate_policy(model, device, episodes=20)
            print(
                f"Update {update:3d}/{total_updates} | "
                f"TrainEpRew(last 20): {mean_train_rew:7.2f} | "
                f"EvalRew: {eval_rew:7.2f} | "
                f"Landings: {landings}/{total_eval}"
            )

            # Training is noisy, so keep the checkpoint with the most landings (ties: higher reward)
            score = (landings, eval_rew)
            if score > best_score:
                best_score = score
                best_eval_reward = eval_rew
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "obs_dim": obs_dim,
                        "act_dim": act_dim,
                        "eval_reward": eval_rew,
                        "eval_landings": landings,
                        "wind_scale": WIND_SCALE,
                    },
                    ckpt_dir / "best_lander.pt",
                )

    env.close()
    print(f"Training finished. Best eval reward: {best_eval_reward:.2f}")

if __name__ == "__main__":
    train()