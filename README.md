<div align="center">

# ScaleAC: Scale Actor-Critic by Replay Ratio

Yaodong Yang · Xingyu Fan · Hongyao Tang · Yi Ma · Guangyong Chen

</div>

Code for the manuscript **ScaleAC: Scale Actor-Critic by Replay Ratio**.

## 1. Overview

Increasing the replay ratio, the number of gradient updates per environment interaction, is a promising way to improve sample efficiency in off-policy reinforcement learning. However, intensive reuse of experience can exacerbate neuron dormancy, destabilize value estimates, and lead to overfitting.

**ScaleAC** combines three complementary components for effective learning at high replay ratios.

- **Periodic soft reset.** Shrink & Perturb interpolates current network parameters with their stored initial values, mitigating neuron dormancy while retaining part of the learned parameters.
- **In-target random minimization.** The target Q-value uses the minimum over a randomly sampled subset of critics to mitigate overestimation.
- **Data augmentation.** Random amplitude scaling for vector observations and random shifts for pixel observations diversify reused experience and mitigate overfitting.

<p align="center">
  <img src="assets/scaleac_method.png" width="100%" alt="The ScaleAC framework">
</p>
<p align="center"><em>The ScaleAC framework for training with a high replay ratio N<sub>RR</sub>.</em></p>

## 2. Experimental settings

We evaluate ScaleAC on vector-based and pixel-based continuous control tasks and extend the method to the modern SimbaV2 architecture. The benchmark configurations are summarized below.

| Benchmark | Tasks | ScaleAC replay ratio $N_{RR}$ | Comparison budget |
|---|---|---:|---:|
| MuJoCo | Hopper-v5, Ant-v5, Walker2d-v5, Humanoid-v5 | 64 | 100k / 300k steps |
| State-based DMC | Walker and dog series | 64 | 100k / 500k steps |
| State-based DMC | Humanoid series | 256 | 500k steps |
| Visual DMC | hopper-hop, quadruped-run, reacher-hard | 8 | 500k frames |
| SimbaV2 extension | dog-run, dog-trot, dog-stand, dog-walk | 4 | 500k steps |

The reported benchmark curves use six independent seeds. The manuscript also examines matched-replay-ratio comparisons, replay-ratio scaling, component ablations, reset mechanisms, and hyperparameter sensitivity.

## 3. Repository structure

```text
REDQ/                   ScaleAC for MuJoCo (PyTorch)
SR-SAC/                 ScaleAC for state-based DMC (JAX)
Adaptive-Replay-Ratio/  ScaleAC for visual DMC (PyTorch)
SimbaV2/                ScaleAC extension to SimbaV2 (JAX)
assets/                 Method schematic
```

Main ScaleAC files

| Implementation | Training entry point | Agent | Configuration |
|---|---|---|---|
| MuJoCo | [train_reset_redq_sac.py](REDQ/experiments/train_reset_redq_sac.py) | [reset_redq_sac.py](REDQ/redq/algos/reset_redq_sac.py) | Command-line arguments |
| State-based DMC | [train_parallel_scaleq.py](SR-SAC/train_parallel_scaleq.py) | [scale_sac_learner.py](SR-SAC/jaxrl/agents/sac/scale_sac_learner.py) | [scale_sac_default.py](SR-SAC/configs/scale_sac_default.py) |
| Visual DMC | [train_scaleq.py](Adaptive-Replay-Ratio/train_scaleq.py) | [scaleq.py](Adaptive-Replay-Ratio/scaleq.py) | [scaleq_config.yaml](Adaptive-Replay-Ratio/cfgs/scaleq_config.yaml) |
| SimbaV2 | [run_online.py](SimbaV2/run_online.py) | [simbaV2_agent.py](SimbaV2/scale_rl/agents/simbaV2/simbaV2_agent.py) | [scaleac_simbaV2.yaml](SimbaV2/configs/agent/scaleac_simbaV2.yaml) |

## 4. Installation

Create a separate Python environment for each implementation. The original codebase documentation is also provided in each subdirectory. Install the appropriate PyTorch or JAX build for your accelerator.

### 4.1 MuJoCo (Python 3.10)

```bash
cd REDQ
pip install -r requirements.txt
pip install -e .
```

### 4.2 State-based DMC (Python 3.10)

The SR-SAC codebase uses the legacy Gym API.

```bash
cd SR-SAC
pip install 'pip==22' 'setuptools==65.5.0' 'wheel==0.38.4'
pip install gym==0.20.0
pip install -r requirements.txt
```

### 4.3 Visual DMC (Python 3.10)

```bash
cd Adaptive-Replay-Ratio
pip install -r requirements.txt
```

### 4.4 SimbaV2 (Python 3.9)

```bash
cd SimbaV2
pip install -r deps/requirements.txt
pip install -e .
```

For GPU training, install the matching CUDA-enabled JAX 0.4.25 wheel using the instructions in the [original SimbaV2 repository](https://github.com/DAVIAN-Robotics/SimbaV2).

## 5. Running

Run the following commands from the repository root using the corresponding environment. Use seeds 0–5 for six independent trials. Set `CUDA_VISIBLE_DEVICES` to select a GPU.

### 5.1 MuJoCo

```bash
cd REDQ
python experiments/train_reset_redq_sac.py \
  --env Ant-v5 --epochs 300 --seed 0 --utd_ratio 64 \
  --num_Q 10 --min_Q 2 --ras 1 --ras_a 0.8 --ras_b 1.2 \
  --reset_interval 2000 --reset_alpha 0.8 --gpu_id 0
```

The recorded runs use 125 epochs for Hopper-v5 and 300 for the other three tasks, with 1,000 environment steps per epoch. The Hopper comparison uses the first 100k steps. Vary `--utd_ratio` to study replay-ratio scaling. Logs are written to `results/` as `progress.txt` and `config.json`.

### 5.2 State-based DMC

```bash
cd SR-SAC
python train_parallel_scaleq.py \
  --env_name=dog-run --seed=0 --num_seeds=6 \
  --max_steps=500000 --updates_per_step=64 --save_dir=results/dog-run_rr64 \
  --resets=true --reset_interval=2000 --reset_alpha=0.8 \
  --critic_n=10 --critic_m=2 --random_amplitude_scaling=true \
  --ras_a=0.8 --ras_b=1.2 --start_from_scratch=true
```

Use `--updates_per_step=256` for the humanoid tasks. Each process trains six seeds in parallel. Evaluation returns are saved as per-seed text files. The walker comparison uses the first 100k environment steps.

### 5.3 Visual DMC

```bash
cd Adaptive-Replay-Ratio
python train_scaleq.py task=hopper_hop seed=0 replay_ratio=8 \
  num_train_frames=501000 hydra.job.chdir=true
```

Use `quadruped_run` or `reacher_hard` for the remaining tasks. The 501k training limit permits evaluation at 500k frames. Evaluation curves are saved as `eval.csv` in the Hydra output directory.

### 5.4 SimbaV2 extension

```bash
cd SimbaV2
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python run_online.py \
  --overrides env=dmc --overrides env.env_name=dog-run \
  --overrides env.num_env_steps=500000 \
  --overrides agent=scaleac_simbaV2 \
  --overrides updates_per_interaction_step=4 \
  --overrides evaluation_per_interaction_step=5000 \
  --overrides metrics_per_interaction_step=5000 \
  --overrides recording_per_interaction_step=99999999 \
  --overrides seed=0 --overrides group_name=scaleac \
  --overrides exp_name=dog-run_rr4
```

Use `dog-trot`, `dog-stand`, or `dog-walk` for the other tasks. The full ScaleAC configuration uses a ten-critic ensemble, randomized target minimization, scaler-only soft resets of the actor and critic, and random amplitude scaling. The actor uses the mean critic estimate. The original SimbaV2 agent is available as `agent=simbaV2`. Results are written locally as `metrics.jsonl` and `config.json`.

## 6. Hyperparameters

The component-specific hyperparameters are shared across the benchmark configurations.

| Hyperparameter | Symbol | Value |
|---|---|---|
| Critic ensemble size | $N$ | 10 |
| Random subset size | $M$ | 2 |
| Soft reset interval | $T_R$ | 2,000 interaction steps |
| Shrink & Perturb interpolation | $\alpha$ | 0.8 |
| Random amplitude scaling range | $[z_a,z_b]$ | [0.8, 1.2] |
| Replay ratio | $N_{RR}$ | See Section 2 |

For MuJoCo, the actor is updated every 20 critic updates and the critic is softly reset. For state-based DMC, the actor is updated after each critic update and both networks are softly reset. The visual implementation additionally resets the encoder and uses random-shift augmentation. With SimbaV2, the reset interpolates the learnable scale parameters while preserving the unit-norm weight directions.

## 7. Citation

If you find this code useful, please cite our manuscript.

```bibtex
@misc{yang2026scaleac,
  title  = {ScaleAC: Scale Actor-Critic by Replay Ratio},
  author = {Yang, Yaodong and Fan, Xingyu and Tang, Hongyao and Ma, Yi and Chen, Guangyong},
  year   = {2026},
  note   = {Manuscript}
}
```

## 8. Acknowledgments

We thank the authors of the following codebases for releasing their implementations.

- [REDQ](https://github.com/watchernyu/REDQ), upstream revision [7b5d1bf](https://github.com/watchernyu/REDQ/tree/7b5d1bff39291a57325a2836bd397a55728960bb).
- [SR-SAC](https://github.com/proceduralia/high_replay_ratio_continuous_control), upstream revision [7fb0f04](https://github.com/proceduralia/high_replay_ratio_continuous_control/tree/7fb0f04).
- [Adaptive Replay Ratio](https://github.com/Guozheng-Ma/Adaptive-Replay-Ratio), upstream revision [dae0d09](https://github.com/Guozheng-Ma/Adaptive-Replay-Ratio/tree/dae0d09).
- [SimbaV2](https://github.com/DAVIAN-Robotics/SimbaV2), upstream revision [86899c2](https://github.com/DAVIAN-Robotics/SimbaV2/tree/86899c2).

Upstream documentation, author attributions, and available license files are included in the respective subdirectories.
