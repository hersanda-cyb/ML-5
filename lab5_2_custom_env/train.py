"""Lab 5.2: pengaruh desain reward terhadap perilaku robot.

Keempat reward punya skala berbeda, jadi tidak adil kalau dibandingkan lewat total
reward. Yang dibandingkan di sini adalah tujuan sebenarnya: apakah robot sampai,
dan berapa langkah yang dibutuhkan.

Jalankan: python train.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from robot_env import GAMMA, REWARD_MODES, Robot1DEnv

HERE = Path(__file__).resolve().parent
TIMESTEPS = 20_000
EVAL_EVERY = 1_024
SEEDS = 5
COLORS = {"sparse": "#c0392b", "distance": "#27ae60", "potential": "#2980b9", "hackable": "#8e44ad"}


def evaluate(model, mode, episodes=20):
    """Jalankan kebijakan yang masih acak (stokastik) dan ukur pencapaian tujuannya."""
    env = Robot1DEnv(reward_mode=mode)
    success, steps, rewards, final_positions = [], [], [], []
    for _ in range(episodes):
        obs, _ = env.reset()
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total += reward
            done = terminated or truncated
        success.append(info["is_success"])
        steps.append(env.steps)
        rewards.append(total)
        final_positions.append(env.position)
    return [float(np.mean(x)) for x in (success, steps, rewards, final_positions)]


class TrackProgress(BaseCallback):
    def __init__(self, mode):
        super().__init__()
        self.mode, self.history = mode, []

    def _on_step(self):
        if self.num_timesteps % EVAL_EVERY == 0:
            self.history.append([self.num_timesteps] + evaluate(self.model, self.mode)[:2])
        return True


def main():
    for mode in REWARD_MODES:
        check_env(Robot1DEnv(reward_mode=mode), skip_render_check=True)
    print("check_env lolos untuk semua mode reward\n")

    curves, results = {}, {}
    for mode in REWARD_MODES:
        runs, finals = [], []
        for seed in range(SEEDS):
            tracker = TrackProgress(mode)
            model = PPO("MlpPolicy", Robot1DEnv(reward_mode=mode), gamma=GAMMA, n_steps=EVAL_EVERY,
                        seed=seed, device="cpu", verbose=0)
            model.learn(TIMESTEPS, callback=tracker)
            runs.append(tracker.history)
            finals.append(evaluate(model, mode))
        curves[mode] = np.array(runs)
        success, steps, reward, position = np.mean(finals, axis=0)
        results[mode] = {"berhasil": success, "langkah": steps, "reward": reward, "posisi_akhir": position}
        print(f"{mode:<10} berhasil {success:>6.1%} | langkah {steps:>6.1f} | "
              f"total reward {reward:>7.1f} | posisi akhir {position:>5.1f}", flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for mode, data in curves.items():
        x = data[0, :, 0]
        axes[0].plot(x, data[:, :, 1].mean(0) * 100, color=COLORS[mode], label=mode)
        axes[1].plot(x, data[:, :, 2].mean(0), color=COLORS[mode], label=mode)
    axes[0].set(title="Robot sampai tujuan (%)", xlabel="Langkah training", ylabel="Persen episode")
    axes[1].set(title="Langkah per episode (minimal 8)", xlabel="Langkah training", ylabel="Langkah")
    axes[1].axhline(8, color="gray", ls="--", lw=1)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"Pengaruh desain reward pada Robot1DEnv (PPO, rata-rata {SEEDS} seed)")
    plt.tight_layout()
    plt.savefig(HERE / "reward_design.png", dpi=130)
    print("Tersimpan: reward_design.png")


if __name__ == "__main__":
    main()
