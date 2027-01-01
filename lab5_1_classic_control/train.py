"""Lab 5.1: DQN dan PPO pada CartPole-v1.

Tiap pengaturan dilatih dengan beberapa seed. Hasil RL sangat bergantung pada
keberuntungan, jadi satu kali training tidak cukup untuk menyimpulkan apa pun.

Jalankan:
    python train.py             # 5 seed
    python train.py --seeds 1   # cepat, hanya untuk mencoba
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TIMESTEPS = 50_000
EVAL_EPISODES = 20
GRID = np.linspace(1_000, TIMESTEPS, 50)   # titik waktu untuk merata-ratakan kurva

# PPO memakai gamma 0.99 dan DQN memakai epsilon akhir 0.05 kalau tidak diubah
CONFIGS = {
    "DQN": ("DQN", {}),
    "PPO": ("PPO", {}),
    "PPO gamma=0.9": ("PPO", {"gamma": 0.9}),
    "DQN eps=0.01": ("DQN", {"exploration_final_eps": 0.01}),
    "DQN eps=0.10": ("DQN", {"exploration_final_eps": 0.10}),
}
PLOTS = {
    "dqn_vs_ppo.png": ("DQN vs PPO", {"DQN": "#e67e22", "PPO": "#003366"}),
    "gamma_ablation.png": ("PPO: gamma 0.9 vs 0.99", {"PPO gamma=0.9": "#c0392b", "PPO": "#27ae60"}),
    "epsilon_ablation.png": ("DQN: epsilon akhir 0.01 vs 0.10",
                             {"DQN eps=0.01": "#8e44ad", "DQN eps=0.10": "#16a085"}),
}


def run(job):
    """Latih satu pengaturan dengan satu seed."""
    import stable_baselines3 as sb3
    import torch
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.monitor import Monitor

    name, seed = job
    torch.set_num_threads(1)
    algorithm, kwargs = CONFIGS[name]
    env = Monitor(gym.make("CartPole-v1"))
    model = getattr(sb3, algorithm)("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **kwargs)
    model.learn(total_timesteps=TIMESTEPS)

    eval_env = Monitor(gym.make("CartPole-v1"))
    eval_env.reset(seed=1000 + seed)
    mean_reward, _ = evaluate_policy(model, eval_env, n_eval_episodes=EVAL_EPISODES, deterministic=True)

    # Kurva belajar: rata-rata 20 episode terakhir di tiap titik waktu
    rewards = np.array(env.get_episode_rewards())
    steps = np.cumsum(env.get_episode_lengths())
    smoothed = np.array([rewards[max(0, i - 19): i + 1].mean() for i in range(len(rewards))])
    curve = np.interp(GRID, steps, smoothed)
    return name, seed, float(mean_reward), curve.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    jobs = [(name, seed) for name in CONFIGS for seed in range(args.seeds)]
    scores = {name: {} for name in CONFIGS}
    curves = {name: [] for name in CONFIGS}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for name, seed, score, curve in pool.map(run, jobs):
            scores[name][seed] = score
            curves[name].append(curve)
            print(f"{name:<15} seed {seed}: {score:.1f}", flush=True)

    print(f"\n{'Pengaturan':<16}{'Rata-rata':>10}{'Std':>8}{'Terendah':>10}{'Tertinggi':>11}")
    for name, by_seed in scores.items():
        values = np.array(list(by_seed.values()))
        print(f"{name:<16}{values.mean():>10.1f}{values.std():>8.1f}{values.min():>10.1f}{values.max():>11.1f}")
    (HERE / "results.json").write_text(json.dumps(scores, indent=2))

    for filename, (title, lines) in PLOTS.items():
        plt.figure(figsize=(10, 5))
        for name, color in lines.items():
            data = np.array(curves[name])
            label = "PPO gamma=0.99" if filename.startswith("gamma") and name == "PPO" else name
            plt.plot(GRID, data.mean(0), color=color, label=label)
            plt.fill_between(GRID, data.min(0), data.max(0), color=color, alpha=0.15)
        plt.xlabel("Langkah training")
        plt.ylabel("Reward per episode")
        plt.title(f"{title} (CartPole-v1, {args.seeds} seed, area = terendah-tertinggi)")
        plt.ylim(0, 520)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(HERE / filename, dpi=130)
        plt.close()
        print(f"Tersimpan: {filename}")


if __name__ == "__main__":
    main()
