# ScaleAC: Scale Actor-Critic by Replay Ratio

This repository contains the ScaleAC implementations for state-based and visual continuous control, including the SimbaV2 extension. Each implementation retains its original codebase and uses a separate Python environment.

## Method overview

ScaleAC improves the sample efficiency of off-policy actor-critic learning by making repeated updates on limited experience more effective at high replay ratios.

![Overview of ScaleAC for high-replay-ratio training](assets/scaleac_method.png)

ScaleAC combines three complementary components.

- **Periodic soft reset.** Shrink & Perturb interpolates current network parameters with their stored initial values to mitigate neuron dormancy while retaining learned parameters.
- **In-target random minimization.** The target Q-value is computed using the minimum over a randomly sampled subset of critics to mitigate overestimation.
- **Data augmentation.** Random amplitude scaling for vector observations and random shifts for pixel observations diversify reused experience and mitigate overfitting.

## Implementations

| Environment | Codebase | ScaleAC entry point |
| --- | --- | --- |
| MuJoCo (states) | [REDQ](https://github.com/watchernyu/REDQ) | `REDQ/experiments/train_reset_redq_sac.py` |
| DMC (states) | [SR-SAC](https://github.com/proceduralia/high_replay_ratio_continuous_control) | `SR-SAC/train_parallel_scaleq.py` |
| DMC (pixels) | [Adaptive Replay Ratio](https://github.com/Guozheng-Ma/Adaptive-Replay-Ratio) | `Adaptive-Replay-Ratio/train_scaleq.py` |
| SimbaV2 extension | [SimbaV2](https://github.com/DAVIAN-Robotics/SimbaV2) | `SimbaV2/run_online.py`, agent=`scaleac_simbaV2` |

Run the commands from the corresponding subdirectory. Use seeds 0–5 for six independent trials. Select the desired GPU with `CUDA_VISIBLE_DEVICES`.

## MuJoCo

Create a Python 3.10 environment and install the MuJoCo v5 dependencies.

```bash
cd REDQ
pip install -r requirements.txt
pip install -e .
python experiments/train_reset_redq_sac.py \
  --env Ant-v5 --epochs 300 --seed 0 --utd_ratio 64 \
  --num_Q 10 --min_Q 2 --ras 1 --ras_a 0.8 --ras_b 1.2 \
  --reset_interval 2000 --reset_alpha 0.8 --gpu_id 0
```

The recorded training runs use 125 epochs for Hopper-v5 and 300 for Ant-v5, Walker2d-v5, and Humanoid-v5, with 1,000 environment steps per epoch. Hopper comparisons can use the first 100k interactions. RR32 is used for matched-RR experiments; change `--utd_ratio` for replay-ratio scaling. The critic reset interval is in environment steps, and the actor update interval is 20 critic updates. `--ras 0` disables amplitude scaling. The results are written to `results/` as `progress.txt` and `config.json`.

## State-based DeepMind Control Suite

Use a separate Python 3.10 environment. The original implementation requires the legacy Gym API. Install Gym before the remaining dependencies using the compatible installer versions below.

```bash
cd SR-SAC
pip install 'pip==22' 'setuptools==65.5.0' 'wheel==0.38.4'
pip install gym==0.20.0
pip install -r requirements.txt
python train_parallel_scaleq.py \
  --env_name=dog-run --seed=0 --num_seeds=6 \
  --max_steps=500000 --updates_per_step=64 --save_dir=results/dog-run_rr64 \
  --resets=true --reset_interval=2000 --reset_alpha=0.8 \
  --critic_n=10 --critic_m=2 --random_amplitude_scaling=true \
  --ras_a=0.8 --ras_b=1.2 --start_from_scratch=true
```

The benchmark uses RR64 for the walker and dog tasks and RR256 for the humanoid tasks. Each process trains six seeds in parallel. The implementation updates the actor after each critic update and records evaluation returns in per-seed text files. The provided requirements use the CUDA 12 JAX stack used by the local experiment codebase. Install a JAX build appropriate for the target accelerator.

## Visual DeepMind Control Suite

Create a separate Python 3.10 environment.

```bash
cd Adaptive-Replay-Ratio
pip install -r requirements.txt
python train_scaleq.py task=hopper_hop seed=0 replay_ratio=8 \
  num_train_frames=501000 hydra.job.chdir=true
```

Use the same command for `quadruped_run` and `reacher_hard`. The 501k training limit permits evaluation at 500k frames. The agent uses the original random-shift augmentation, ten critics with randomized target minimization, and soft resets of the encoder, actor and critic. Evaluation curves are saved as `eval.csv` under the Hydra output directory.

## SimbaV2 extension

Use a separate Python 3.9 environment, with the original JAX/Flax stack specified in `deps/requirements.txt`.

```bash
cd SimbaV2
pip install -r deps/requirements.txt
pip install -e .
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

Install the matching CUDA-enabled JAX 0.4.25 wheel when using a GPU, as described in the original SimbaV2 documentation. The full ScaleAC configuration activates the ten-critic ensemble, random minimization over two critics, the scaler-only soft reset of actor and critic, and amplitude scaling. The actor aggregates the critic ensemble by its mean when randomized target minimization is enabled. The default SimbaV2 configuration remains available as `agent=simbaV2`.

Use `dog-trot`, `dog-stand`, and `dog-walk` with the same budget for the other dog tasks. The replay-ratio parameter preserves the codebase convention of updates per interaction step. Results are written locally as `metrics.jsonl` and `config.json`.

## Acknowledgments and source versions

The four implementations build on the following upstream repositories. Original author attributions and available license files are included in each subdirectory.

- REDQ: [7b5d1bf](https://github.com/watchernyu/REDQ/tree/7b5d1bff39291a57325a2836bd397a55728960bb).
- SR-SAC: [7fb0f04](https://github.com/proceduralia/high_replay_ratio_continuous_control/tree/7fb0f04).
- Adaptive Replay Ratio: [dae0d09](https://github.com/Guozheng-Ma/Adaptive-Replay-Ratio/tree/dae0d09).
- SimbaV2: [86899c2](https://github.com/DAVIAN-Robotics/SimbaV2/tree/86899c2).

The per-codebase README files preserve the upstream documentation and citations.
