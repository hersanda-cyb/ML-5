"""Lab 5.4: PPO pada CartPole-v1 dengan TorchRL.

Alurnya: collector mengumpulkan data -> GAE menghitung advantage -> ClipPPOLoss
memperbarui policy dan value network. Semua data dibawa dalam TensorDict.

Jalankan: python train.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tensordict.nn import TensorDictModule
from torch.distributions import Categorical
from torchrl.envs import ExplorationType, GymEnv, RewardSum, StepCounter, TransformedEnv, set_exploration_type
from torchrl.modules import ProbabilisticActor, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

try:
    from torchrl.collectors import Collector                            # TorchRL baru
except ImportError:
    from torchrl.collectors import SyncDataCollector as Collector       # TorchRL 0.10 ke bawah

SEED = 0
FRAMES_PER_BATCH = 1_000
TOTAL_FRAMES = 60_000
EPOCHS = 10
MINIBATCH = 250
LR = 1e-3


def make_env():
    env = TransformedEnv(GymEnv("CartPole-v1", categorical_action_encoding=True))
    env.append_transform(StepCounter())
    env.append_transform(RewardSum())
    env.set_seed(SEED)
    return env


def mlp(outputs):
    return nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))


def evaluate(actor, episodes=10):
    env = make_env()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        lengths = [env.rollout(500, actor).shape[0] for _ in range(episodes)]
    env.close()
    return sum(lengths) / len(lengths)


def main():
    torch.manual_seed(SEED)
    # Model dan batch-nya kecil, jadi CPU lebih cepat daripada GPU di sini
    env = make_env()
    actor = ProbabilisticActor(
        TensorDictModule(mlp(2), in_keys=["observation"], out_keys=["logits"]),
        in_keys=["logits"], spec=env.action_spec, distribution_class=Categorical, return_log_prob=True)
    critic = ValueOperator(mlp(1), in_keys=["observation"])

    advantage = GAE(gamma=0.99, lmbda=0.95, value_network=critic, average_gae=True)
    loss_module = ClipPPOLoss(actor, critic, clip_epsilon=0.2)
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=LR)
    collector = Collector(env, actor, frames_per_batch=FRAMES_PER_BATCH, total_frames=TOTAL_FRAMES)

    print(f"Sebelum training: {evaluate(actor):.1f} langkah per episode")
    frames, rewards = [], []
    for i, batch in enumerate(collector, start=1):
        for _ in range(EPOCHS):
            with torch.no_grad():
                advantage(batch)
            for index in torch.randperm(FRAMES_PER_BATCH).split(MINIBATCH):
                losses = loss_module(batch[index])
                loss = losses["loss_objective"] + losses["loss_critic"] + losses["loss_entropy"]
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(loss_module.parameters(), 0.5)
                optimizer.step()

        finished = batch["next", "done"].squeeze(-1)
        if finished.any():
            frames.append(i * FRAMES_PER_BATCH)
            rewards.append(batch["next", "episode_reward"][finished].mean().item())
        if i % 10 == 0:
            print(f"{i * FRAMES_PER_BATCH:>6} langkah | reward per episode {rewards[-1]:.1f}", flush=True)
    collector.shutdown()
    print(f"Sesudah training: {evaluate(actor):.1f} langkah per episode (maksimum 500)")

    plt.figure(figsize=(9, 4.5))
    plt.plot(frames, rewards, color="#c0392b")
    plt.xlabel("Langkah training")
    plt.ylabel("Reward per episode")
    plt.title("PPO dengan TorchRL pada CartPole-v1")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent / "torchrl_ppo.png", dpi=130)
    print("Tersimpan: torchrl_ppo.png")


if __name__ == "__main__":
    main()
