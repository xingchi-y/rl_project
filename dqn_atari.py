# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/dqn/#dqn_ataripy
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym

try:
    import ale_py  # noqa: F401  (ale-py>=0.9 only registers the Atari envs once it is imported)
except ImportError:
    pass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl_utils.atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)
from cleanrl_utils.buffers import ReplayBuffer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "BreakoutNoFrameskip-v4"
    """the id of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    learning_rate: float = 1e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = 1000000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 1.0
    """the target network update rate"""
    target_network_frequency: int = 1000
    """the timesteps it takes to update the target network"""
    batch_size: int = 32
    """the batch size of sample from the reply memory"""
    start_e: float = 1
    """the starting epsilon for exploration"""
    end_e: float = 0.01
    """the ending epsilon for exploration"""
    exploration_fraction: float = 0.10
    """the fraction of `total-timesteps` it takes from start-e to go end-e"""
    learning_starts: int = 80000
    """timestep to start learning"""
    train_frequency: int = 4
    """the frequency of training"""

    # Double DQN / Q-value logging (CS546 project)
    double_dqn: bool = False
    """if toggled, use Double DQN targets: online net picks argmax action, target net evaluates it"""
    num_eval_states: int = 1000
    """number of fixed states (collected by the random policy before learning starts) used to track average max Q"""
    q_eval_frequency: int = 10000
    """how often (in timesteps) to log the average max Q-value over the fixed state set"""
    true_return_eval_frequency: int = 250000
    """how often (in timesteps) to run eval episodes and log max Q vs. the true discounted return (0 disables)"""
    true_return_eval_episodes: int = 3
    """number of full games (all lives) played per true-return evaluation"""
    true_return_eval_max_steps: int = 20000
    """hard cap on agent steps per true-return evaluation (keeps it cheap)"""
    true_return_eval_epsilon: float = 0.05
    """epsilon of the epsilon-greedy policy used in the true-return evaluation"""


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        env = ClipRewardEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayScaleObservation(env)
        env = gym.wrappers.FrameStack(env, 4)

        env.action_space.seed(seed)
        return env

    return thunk


# ALGO LOGIC: initialize agent here:
class QNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, env.single_action_space.n),
        )

    def forward(self, x):
        return self.network(x / 255.0)


def evaluate_true_return(q_network, args, device, seed):
    """Play a few games with an epsilon-greedy policy in a *separate* env and compare, over all visited states,
    the network's estimate max_a Q(s, a) with the actual discounted return G_t = sum_k gamma^k r_{t+k}
    (van Hasselt et al., Double DQN, Fig. 3).

    The eval env uses the same wrappers as training (clipped rewards, episodic life), so G_t is computed on the
    same quantity Q is trained to predict: rewards are clipped to {-1, 0, 1} and a lost life ends the return.
    It has its own seed and its own RNG, so the training env and the global `random`/numpy/torch RNGs are untouched.
    """
    env = make_env(args.env_id, seed, 1, False, "")()
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n

    max_qs, rewards, ends = [], [], []  # ends[t]: 0 = continues, 1 = terminated (life lost / game over), 2 = cut off
    game_scores = []
    obs, _ = env.reset(seed=seed)
    games, steps = 0, 0
    with torch.no_grad():
        while games < args.true_return_eval_episodes and steps < args.true_return_eval_max_steps:
            q = q_network(torch.as_tensor(np.asarray(obs)[None], dtype=torch.float32, device=device))[0]
            max_qs.append(q.max().item())
            if rng.random() < args.true_return_eval_epsilon:
                action = int(rng.integers(n_actions))
            else:
                action = int(q.argmax().item())
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            rewards.append(float(reward))
            if terminated or truncated:
                ends.append(1 if terminated else 2)
                if "episode" in info:  # RecordEpisodeStatistics only reports at the real game over
                    games += 1
                    game_scores.append(float(np.asarray(info["episode"]["r"]).reshape(-1)[0]))
                obs, _ = env.reset()
            else:
                ends.append(0)
    env.close()
    if ends and ends[-1] == 0:
        ends[-1] = 2  # stopped by the step cap: the return of the last segment is truncated

    # Discounted return, computed backwards; it restarts at every life loss (as the TD target does via `dones`).
    # For segments that were cut off (not a real terminal), drop the last K states, where gamma^K < 0.01,
    # because their return is missing most of its future and would be biased low.
    tail = int(np.ceil(np.log(0.01) / np.log(args.gamma))) if args.gamma < 1 else len(rewards)
    T = len(rewards)
    returns = np.zeros(T)
    valid = np.ones(T, dtype=bool)
    g, dist, cut_segment = 0.0, 0, False
    for t in range(T - 1, -1, -1):
        if ends[t] != 0:
            g, dist, cut_segment = 0.0, 0, ends[t] == 2
        g = rewards[t] + args.gamma * g
        returns[t] = g
        if cut_segment and dist < tail:
            valid[t] = False
        dist += 1

    if not valid.any():
        return None
    max_qs = np.asarray(max_qs)
    return {
        "avg_max_q": float(max_qs[valid].mean()),
        "true_discounted_return": float(returns[valid].mean()),
        "num_states": int(valid.sum()),
        "game_score": float(np.mean(game_scores)) if game_scores else None,
    }


def linear_schedule(start_e: float, end_e: float, duration: int, t: int):
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


if __name__ == "__main__":
    args = tyro.cli(Args)
    assert args.num_envs == 1, "vectorized envs are not supported at the moment"
    algo_tag = "ddqn" if args.double_dqn else "dqn"
    run_name = (
        f"{args.env_id}__{args.exp_name}__{algo_tag}_C{args.target_network_frequency}__{args.seed}__{int(time.time())}"
    )
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    # device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    if torch.cuda.is_available() and args.cuda:
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("device:", device)

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    q_network = QNetwork(envs).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    target_network = QNetwork(envs).to(device)
    target_network.load_state_dict(q_network.state_dict())

    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        optimize_memory_usage=True,
        handle_timeout_termination=False,
    )
    start_time = time.time()
    eval_states = None  # fixed state set for Q-value tracking, filled once learning starts

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):
        # ALGO LOGIC: put action logic here
        epsilon = linear_schedule(args.start_e, args.end_e, args.exploration_fraction * args.total_timesteps, global_step)
        if random.random() < epsilon:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            q_values = q_network(torch.Tensor(obs).to(device))
            actions = torch.argmax(q_values, dim=1).cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                    writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            # Fixed state set: sampled once from the buffer (filled by the random policy) so Q estimates
            # are compared on the same kind of states across DQN / Double DQN / different C.
            if eval_states is None:
                eval_states = rb.sample(args.num_eval_states).observations.clone()

            if global_step % args.q_eval_frequency == 0:
                with torch.no_grad():
                    eval_q = q_network(eval_states).max(dim=1)[0].mean().item()
                writer.add_scalar("q_estimates/avg_max_q_fixed_states", eval_q, global_step)

            # Q estimate vs. true discounted return on the states the current policy actually visits
            if args.true_return_eval_frequency > 0 and global_step % args.true_return_eval_frequency == 0:
                eval_start = time.time()
                res = evaluate_true_return(q_network, args, device, seed=args.seed + 100000 + global_step)
                if res is not None:
                    writer.add_scalar("q_estimates/eval_avg_max_q", res["avg_max_q"], global_step)
                    writer.add_scalar("q_estimates/true_discounted_return", res["true_discounted_return"], global_step)
                    writer.add_scalar(
                        "q_estimates/overestimation", res["avg_max_q"] - res["true_discounted_return"], global_step
                    )
                    writer.add_scalar("q_estimates/eval_num_states", res["num_states"], global_step)
                    if res["game_score"] is not None:
                        writer.add_scalar("eval/periodic_game_score", res["game_score"], global_step)
                    print(
                        f"global_step={global_step}, eval max Q={res['avg_max_q']:.3f}, "
                        f"true discounted return={res['true_discounted_return']:.3f} "
                        f"({res['num_states']} states, {time.time() - eval_start:.1f}s)"
                    )

            if global_step % args.train_frequency == 0:
                data = rb.sample(args.batch_size)
                with torch.no_grad():
                    if args.double_dqn:
                        # Double DQN: select action with online network, evaluate it with target network
                        next_actions = q_network(data.next_observations).argmax(dim=1, keepdim=True)
                        target_max = target_network(data.next_observations).gather(1, next_actions).squeeze(1)
                    else:
                        target_max, _ = target_network(data.next_observations).max(dim=1)
                    td_target = data.rewards.flatten() + args.gamma * target_max * (1 - data.dones.flatten())
                old_val = q_network(data.observations).gather(1, data.actions).squeeze()
                loss = F.mse_loss(td_target, old_val)

                if global_step % 1000 == 0:
                    writer.add_scalar("losses/td_loss", loss, global_step)
                    writer.add_scalar("losses/q_values", old_val.mean().item(), global_step)
                    writer.add_scalar("q_estimates/td_target_mean", td_target.mean().item(), global_step)
                    # print("SPS:", int(global_step / (time.time() - start_time)))
                    # writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

                # optimize the model
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # update target network
            if global_step % args.target_network_frequency == 0:
                for target_network_param, q_network_param in zip(target_network.parameters(), q_network.parameters()):
                    target_network_param.data.copy_(
                        args.tau * q_network_param.data + (1.0 - args.tau) * target_network_param.data
                    )

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(q_network.state_dict(), model_path)
        print(f"model saved to {model_path}")
        from cleanrl_utils.evals.dqn_eval import evaluate

        episodic_returns = evaluate(
            model_path,
            make_env,
            args.env_id,
            eval_episodes=10,
            run_name=f"{run_name}-eval",
            Model=QNetwork,
            device=device,
            epsilon=args.end_e,
        )
        for idx, episodic_return in enumerate(episodic_returns):
            writer.add_scalar("eval/episodic_return", episodic_return, idx)

        if args.upload_model:
            from cleanrl_utils.huggingface import push_to_hub

            repo_name = f"{args.env_id}-{args.exp_name}-seed{args.seed}"
            repo_id = f"{args.hf_entity}/{repo_name}" if args.hf_entity else repo_name
            push_to_hub(args, episodic_returns, repo_id, "DQN", f"runs/{run_name}", f"videos/{run_name}-eval")

    envs.close()
    writer.close()
    elapsed = int(time.time() - start_time)
    print(f"Total time: {elapsed // 3600}h {elapsed % 3600 // 60}m {elapsed % 60}s ({elapsed}s)")