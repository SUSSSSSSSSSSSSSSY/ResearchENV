import csv
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical

from hqlab.diagnostics import count_circuit_evals
from hqlab.runlog import json_safe
from hqlab.models import build_model, quantum_layers
from hqlab.models.actor_critic import ActorCritic
from hqlab.rl.envs import make_env
from hqlab.train import set_seed

_METRICS = (
    "step", "episodes", "episode_return_mean", "td_error_var", "actor_loss", "critic_loss",
    "entropy", "circuit_evals", "elapsed_time_s",
)


@torch.no_grad()
def _evaluate(model: ActorCritic, env: gym.Env, seed: int, episodes: int, device: torch.device) -> list[float]:
    model.eval()
    returns = []
    for k in range(episodes):
        obs, _ = env.reset(seed=10_000 + seed * 100 + k)
        total = 0.0
        done = False
        while not done:
            logits, _ = model(torch.as_tensor(obs, device=device).unsqueeze(0))
            obs, reward, terminated, truncated, _ = env.step(int(logits.argmax(dim=1).item()))
            total += reward
            done = terminated or truncated
        returns.append(float(total))
    return returns


def _optimizer(model: ActorCritic, settings: dict) -> torch.optim.Adam:
    quantum = list(model.critic.quantum.parameters())
    slot_ids = {id(param) for param in quantum}
    critic = [param for param in model.critic.parameters() if id(param) not in slot_ids]
    return torch.optim.Adam([
        {"params": model.actor.parameters(), "lr": settings["lr_actor"], "name": "actor"},
        {"params": critic, "lr": settings["lr_critic"], "name": "critic"},
        {"params": quantum, "lr": settings["lr_quantum"], "name": "quantum"},
    ])


def train_a2c(cfg: dict, run_dir: str | Path | None = None) -> dict:
    """Train batched A2C and return history and greedy episode returns."""
    start = perf_counter()
    seed, settings = cfg["seed"], cfg["rl"]
    set_seed(seed)
    device = torch.device(cfg["device"])
    n_envs = settings["num_envs"]
    n_steps, total_steps = settings["n_steps"], settings["total_steps"]
    log_every, eval_episodes = settings["log_every"], settings["eval_episodes"]
    if min(n_envs, n_steps, log_every, eval_episodes) < 1 or total_steps < 0:
        raise ValueError("A2C requires positive rollout, logging and evaluation sizes and nonnegative total_steps")

    action_rng = torch.Generator(device=device).manual_seed(seed + 17)
    history = []
    steps = episodes = 0
    next_log = log_every
    with ExitStack() as stack:
        envs = []
        initial = []
        for k in range(n_envs):
            env_seed = seed * 1000 + k
            env = make_env(settings["env"], env_seed)
            stack.callback(env.close)
            envs.append(env)
            initial.append(env.reset(seed=env_seed)[0])
        obs = np.stack(initial)
        model = build_model(cfg, tuple(obs.shape[1:]), int(envs[0].action_space.n)).to(device)
        optimizer = _optimizer(model, settings)
        shots = cfg["backend"]["shots"]
        if shots is not None:
            shot_rng = torch.Generator().manual_seed(seed + 23)
            for _, layer in quantum_layers(model):
                layer.set_shots(shots, shot_rng)

        writer = None
        output = Path(run_dir) if run_dir is not None else None
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            metrics = stack.enter_context((output / "metrics.csv").open("w", newline="", encoding="utf-8"))
            writer = csv.DictWriter(metrics, fieldnames=_METRICS)
            writer.writeheader()
            metrics.flush()

        running_returns = np.zeros(n_envs, dtype=np.float64)
        finished_returns = []
        window_advantages = []
        window_losses = []
        gamma = settings["gamma"]
        while steps < total_steps:
            values, log_probs, entropies = [], [], []
            rewards, continuations = [], []
            truncated_obs: list[np.ndarray] = []
            truncated_indices: list[tuple[int, int]] = []
            rollout = min(n_steps, (total_steps - steps + n_envs - 1) // n_envs)
            for t in range(rollout):
                batch = min(n_envs, total_steps - steps)
                logits, value = model(torch.as_tensor(obs[:batch], device=device))
                policy = Categorical(logits=logits)
                actions = torch.multinomial(policy.probs, 1, generator=action_rng).squeeze(1)
                values.append(value)
                log_probs.append(policy.log_prob(actions))
                entropies.append(policy.entropy())

                reward_row = []
                continuation_row = []
                # CPU tensors share memory with obs, which autograd saves for the actor.
                next_obs = obs.copy()
                for k, action in enumerate(actions.tolist()):
                    env = envs[k]
                    state, reward, terminated, truncated, _ = env.step(action)
                    reward_row.append(reward)
                    done = terminated or truncated
                    continuation_row.append(not done)
                    running_returns[k] += reward
                    if done:
                        if truncated and not terminated:
                            truncated_obs.append(state)
                            truncated_indices.append((t, k))
                        finished_returns.append(running_returns[k])
                        running_returns[k] = 0.0
                        episodes += 1
                        state, _ = env.reset()
                    next_obs[k] = state
                obs = next_obs
                rewards.append(value.new_tensor(reward_row))
                continuations.append(value.new_tensor(continuation_row, dtype=torch.bool))
                steps += batch

            with torch.no_grad():
                bootstrap = torch.as_tensor(np.concatenate((obs, np.stack(truncated_obs)), axis=0)
                                            if truncated_obs else obs, device=device)
                _, next_values = model(bootstrap)
                for (t, k), value in zip(truncated_indices, next_values[n_envs:]):
                    rewards[t][k] += gamma * value
                running = next_values[:n_envs]
                returns = []
                for reward, continued in zip(reversed(rewards), reversed(continuations)):
                    batch = len(reward)
                    target = reward + gamma * torch.where(continued, running[:batch], 0.0)
                    returns.append(target)
                    running = torch.cat((target, running[batch:]))
                targets = torch.cat(returns[::-1])

            estimates = torch.cat(values)
            advantages = targets - estimates
            entropy = torch.cat(entropies).mean()
            actor_loss = -(torch.cat(log_probs) * advantages.detach()).mean() - settings["entropy_coef"] * entropy
            critic_loss = advantages.square().mean()
            loss = actor_loss + settings["value_coef"] * critic_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            optimizer.step()

            window_advantages.append(advantages.detach())
            window_losses.append(torch.stack((actor_loss, critic_loss, entropy)).detach())
            if steps >= next_log or steps == total_steps:
                actor_mean, critic_mean, entropy_mean = torch.stack(window_losses).mean(dim=0).tolist()
                row = {
                    "step": steps, "episodes": episodes,
                    "episode_return_mean": float(np.mean(finished_returns)) if finished_returns else float("nan"),
                    "td_error_var": float(torch.cat(window_advantages).var(correction=0)),
                    "actor_loss": actor_mean, "critic_loss": critic_mean, "entropy": entropy_mean,
                    "circuit_evals": count_circuit_evals(model), "elapsed_time_s": perf_counter() - start,
                }
                history.append(row)
                if writer is not None:
                    writer.writerow(row)
                    metrics.flush()
                finished_returns.clear()
                window_advantages.clear()
                window_losses.clear()
                next_log = (steps // log_every + 1) * log_every

        eval_env = make_env(settings["env"], 10_000 + seed * 100)
        stack.callback(eval_env.close)
        eval_returns = _evaluate(model, eval_env, seed, eval_episodes, device)
        if output is not None:
            checkpoints = output / "checkpoints"
            checkpoints.mkdir(exist_ok=True)
            torch.save(model.state_dict(), checkpoints / "final.pt")
        return {
            "eval_returns": eval_returns, "mean_return": float(np.mean(eval_returns)),
            "return_std": float(np.std(eval_returns)), "history": history, "steps": steps,
            "wall_clock_s": perf_counter() - start, "circuit_evals": count_circuit_evals(model),
            "episodes": episodes,
        }


def run_rl(cfg: dict, run_dir: str | Path) -> dict:
    """Train an RL experiment and write its summary to the run directory."""
    run_dir = Path(run_dir)
    summary = train_a2c(cfg, run_dir)
    summary.update(run_dir=str(run_dir), run_id=run_dir.name, experiment=cfg["experiment"],
                   variant=cfg["variant"], seed=cfg["seed"])
    (run_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
