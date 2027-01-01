"""Lab 5.2: environment Gymnasium buatan sendiri, robot 1D yang harus mencapai tujuan."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

LIMIT = 10.0
GAMMA = 0.99
REWARD_MODES = ("sparse", "distance", "potential", "hackable")


class Robot1DEnv(gym.Env):
    """Robot bergerak di garis [-10, 10] dan harus mencapai posisi goal.

    Observasi : [posisi, goal]
    Aksi      : 0 = kiri, 1 = kanan
    Reward    :
      sparse    : +10 saat sampai, selain itu 0
      distance  : sparse + penalti 0.1 x jarak di tiap langkah
      potential : sparse + gamma * phi(s') - phi(s), dengan phi = -jarak (Ng dkk., 1999)
      hackable  : sparse + bonus 0.5 x |posisi|. Sengaja dirancang buruk untuk
                  memperlihatkan reward hacking.
    """

    metadata = {"render_modes": []}

    def __init__(self, goal=8.0, max_steps=100, reward_mode="sparse"):
        super().__init__()
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode harus salah satu dari {REWARD_MODES}")
        self.goal = goal
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-LIMIT, LIMIT, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.position = 0.0
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        old_distance = abs(self.position - self.goal)
        move = 1.0 if action == 1 else -1.0
        # Ada dinding di kedua ujung, jadi posisi tidak pernah keluar dari observation_space
        self.position = float(np.clip(self.position + move, -LIMIT, LIMIT))
        self.steps += 1

        distance = abs(self.position - self.goal)
        terminated = distance < 0.5
        truncated = self.steps >= self.max_steps and not terminated

        reward = 10.0 if terminated else 0.0
        if self.reward_mode == "distance":
            reward -= 0.1 * distance
        elif self.reward_mode == "potential":
            # Potensial di state akhir harus 0 supaya kebijakan optimal tidak berubah
            new_phi = 0.0 if terminated else -distance
            reward += GAMMA * new_phi + old_distance
        elif self.reward_mode == "hackable":
            reward += 0.5 * abs(self.position)

        return self._get_obs(), reward, terminated, truncated, {"is_success": terminated}

    def _get_obs(self):
        return np.array([self.position, self.goal], dtype=np.float32)
