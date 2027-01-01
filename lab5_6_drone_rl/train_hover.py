"""Lab 5.6: melatih drone melayang di ketinggian 1 meter.

Memakai simulator fisika gym-pybullet-drones. Keempat motor diberi kecepatan yang
sama (ONE_D_RPM), jadi yang dipelajari adalah mengatur ketinggian, bukan
menyeimbangkan kemiringan.

Jalankan:
    python train_hover.py            # latih lalu uji
    python train_hover.py --eval     # uji model yang sudah ada
    python train_hover.py --eval --gui   # uji sambil melihat drone-nya
"""
import argparse
import time
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

try:
    from gym_pybullet_drones.envs import HoverAviary
    from gym_pybullet_drones.utils.enums import ActionType, ObservationType
except ImportError:
    raise SystemExit("gym-pybullet-drones belum terpasang. Lihat README bagian Lab 5.6.")

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "hover_ppo.zip"
TIMESTEPS = 300_000
TARGET_HEIGHT = 1.0
EVAL_EPISODES = 1   # posisi awal selalu sama, jadi semua percobaan hasilnya identik


class FlattenDrone(gym.Wrapper):
    """Mengubah bentuk (1, N) milik simulator menjadi (N,) supaya cocok dengan MlpPolicy."""

    def __init__(self, env):
        super().__init__(env)
        flat = lambda box: gym.spaces.Box(box.low.flatten(), box.high.flatten(), dtype=np.float32)
        self.observation_space = flat(env.observation_space)
        self.action_space = flat(env.action_space)
        self._action_shape = env.action_space.shape

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs.flatten().astype(np.float32), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(self._action_shape)
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs.flatten().astype(np.float32), float(reward), bool(terminated), bool(truncated), info


def make_env(gui=False):
    return FlattenDrone(HoverAviary(gui=gui, obs=ObservationType.KIN, act=ActionType.ONE_D_RPM))


def train():
    env = make_vec_env(make_env, n_envs=4, seed=0)
    model = PPO("MlpPolicy", env, seed=0, device="cpu", verbose=0)
    print(f"Melatih {TIMESTEPS:,} langkah...")
    start = time.time()
    model.learn(TIMESTEPS)
    model.save(MODEL_PATH)
    env.close()
    print(f"Selesai dalam {(time.time() - start) / 60:.1f} menit. Model: {MODEL_PATH.name}")


def evaluate(gui=False):
    """Uji di simulator yang sama, lalu catat ketinggian drone di setiap langkah."""
    if not MODEL_PATH.exists():
        raise SystemExit("Model belum ada. Jalankan dulu tanpa --eval.")
    model = PPO.load(MODEL_PATH, device="cpu")
    env = make_env(gui)
    frequency = env.unwrapped.CTRL_FREQ
    flights = []
    for episode in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=100 + episode)
        heights, done = [obs[2]], False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            heights.append(obs[2])
            done = terminated or truncated
            if gui:
                time.sleep(1 / frequency)
        flights.append(np.array(heights))
    env.close()

    for i, heights in enumerate(flights, start=1):
        late = heights[len(heights) // 2:]
        print(f"Percobaan {i}: terbang {len(heights) / frequency:.1f} detik | "
              f"tinggi rata-rata paruh kedua {late.mean():.3f} m | "
              f"selisih dari target {np.abs(late - TARGET_HEIGHT).mean() * 100:.1f} cm")

    plt.figure(figsize=(9, 4.5))
    for heights in flights:
        plt.plot(np.arange(len(heights)) / frequency, heights, color="darkorange", alpha=0.6)
    plt.axhline(TARGET_HEIGHT, color="green", ls="--", label="Target 1 meter")
    plt.xlabel("Waktu (detik)")
    plt.ylabel("Ketinggian (meter)")
    plt.title("Ketinggian drone saat diuji (PPO, gym-pybullet-drones)")
    plt.ylim(0, 1.5)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(HERE / "hover_eval.png", dpi=130)
    print("Tersimpan: hover_eval.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="uji saja, tanpa melatih")
    parser.add_argument("--gui", action="store_true", help="tampilkan jendela simulator")
    args = parser.parse_args()
    if not args.eval:
        train()
    evaluate(args.gui)
