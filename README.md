# DQN vs Double DQN on Atari

Reproduces the Q-value overestimation result from Double DQN (van Hasselt et al.) using CleanRL's `dqn_atari.py`,
and extends it with a sweep over the target network update interval C.

## Install

Python 3.11:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install "gymnasium==0.29.1" "ale-py==0.8.1" "autorom[accept-rom-license]" "numpy<2" \
    torch tyro tensorboard opencv-python matplotlib
```

## Run

All runs use BreakoutNoFrameskip-v4 (the default `--env-id`), 2M environment steps and `--train-frequency 8`
(the paper uses 4; reduced for compute). Run `python dqn_atari.py --help` for all options.

### 1. Reproduction: DQN vs Double DQN (C = 1000, 3 seeds)

```bash
python dqn_atari.py --seed 1 --exp-name dqn --total-timesteps 2000000 --train-frequency 8
python dqn_atari.py --seed 1 --double-dqn --exp-name ddqn --total-timesteps 2000000 --train-frequency 8
python dqn_atari.py --seed 2 --exp-name dqn --total-timesteps 2000000 --train-frequency 8
python dqn_atari.py --seed 2 --double-dqn --exp-name ddqn --total-timesteps 2000000 --train-frequency 8
python dqn_atari.py --seed 3 --exp-name dqn --total-timesteps 2000000 --train-frequency 8
python dqn_atari.py --seed 3 --double-dqn --exp-name ddqn --total-timesteps 2000000 --train-frequency 8
```

`--target-network-frequency` defaults to 1000, so these runs are tagged `_C1000`.

### 2. Extension: target network update interval C (Double DQN, seeds 1 and 2)

C is counted in environment steps (with `--train-frequency 8`, C = 1000 means a target sync every 125 gradient
updates). The Double DQN runs at C = 1000 for seeds 1 and 2 are reused from the reproduction.
Train the remaining configurations with:

```bash
for seed in 1 2; do
    for interval in 500 2000 5000 10000; do
        python dqn_atari.py --seed "$seed" --double-dqn --exp-name ddqn \
            --total-timesteps 2000000 --train-frequency 8 \
            --target-network-frequency "$interval" || exit 1
    done
done
```

Each 2M-step run takes about 2 hours on an Apple-silicon Mac (MPS). Don't run more than two at once on 32 GB:
each run's replay buffer holds 1M frames.

## Results

The submission includes the TensorBoard logs for all 14 runs, so the plots can be regenerated without retraining.
Logs are saved in `runs/` (`runs/<env>__<exp_name>__<exp_name>_C<C>__<seed>__<timestamp>`). View them with:

```bash
tensorboard --logdir runs
```

### Plots

```bash
# DQN vs Double DQN, all seeds, C = 1000 only
python plot_results.py --run-filter _C1000__

# Double DQN C sweep used in the report (same two seeds at every interval)
python plot_c_sweep.py --seeds 1 2
```

Both scripts write to `figures/`:

- `plot_results.py`: `q_estimate_vs_true_return.png`, `q_estimates_overestimation.png`, `eval_periodic_game_score.png`,
  `q_estimates_avg_max_q_fixed_states.png`, other training curves, and `overestimation_table.csv`.
- `plot_c_sweep.py`: `c_sweep_overestimation.png`, `c_sweep_q_fixed_states.png`, `c_sweep_score.png`,
  and `c_sweep_table.csv`. Runs that are still training are skipped automatically.
