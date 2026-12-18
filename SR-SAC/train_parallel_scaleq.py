import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import random

import numpy as np
import tqdm
from absl import app, flags
from ml_collections import config_flags

from jaxrl.agents import ScaleSACLearner
from jaxrl.datasets import ParallelReplayBuffer
from jaxrl.evaluation import evaluate
from jaxrl.utils import make_env
import copy
import pickle

import wandb
os.environ["WANDB_MODE"] = "offline"

FLAGS = flags.FLAGS

flags.DEFINE_string('exp', '', 'Experiment description (not actually used).')
flags.DEFINE_string('env_name', 'cheetah-run', 'Environment name.')
flags.DEFINE_string('save_dir', './tmp/', 'Tensorboard logging dir.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_integer('eval_episodes', 10,'Number of episodes used for evaluation.')
flags.DEFINE_integer('log_interval', 1000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 5000, 'Eval interval.')
flags.DEFINE_integer('batch_size', 256, 'Mini batch size.')
flags.DEFINE_integer('checkpoint_freq', int(5e4), 'Frequency at which to save agent and buffer.')
flags.DEFINE_integer('max_steps', int(1e6), 'Number of training steps.')
flags.DEFINE_integer('replay_buffer_size', int(1e6), 'Number of training steps.')
flags.DEFINE_integer('start_training', int(1e4),'Number of training steps to start training.')
flags.DEFINE_boolean('tqdm', True, 'Use tqdm progress bar.')
flags.DEFINE_boolean('start_from_scratch', False, 'Avoid loading checkpoints.')
flags.DEFINE_integer('updates_per_step', 32, 'Number of updates per step.')
flags.DEFINE_integer('num_seeds', 6, 'Number of parallel seeds to run.')
flags.DEFINE_integer('reset_interval', int(2000), 'Number of training environment steps between resets.')
flags.DEFINE_boolean('resets', True, 'Whether to reset the agent.')
flags.DEFINE_float('reset_alpha', 0.8, 'Keep alpha% network parameters.')
flags.DEFINE_float('ras_a', 0.8, 'Random amplitude scaling range a.')
flags.DEFINE_float('ras_b', 1.2, 'Random amplitude scaling range b.')
flags.DEFINE_boolean('random_amplitude_scaling', True, 'Whether to reset the agent.')
flags.DEFINE_integer('critic_n', 10, 'Number of critic ensemble.')
flags.DEFINE_integer('critic_m', 2, 'Number of random minimization.')
config_flags.DEFINE_config_file(
    'config',
    'configs/scale_sac_default.py',
    'File path to the training hyperparameter configuration.',
    lock_config=False)


def log_multiple_seeds_to_wandb(step, infos):
    dict_to_log = {}
    for info_key in infos:
        for seed, value in enumerate(infos[info_key]):
            dict_to_log[f'seed{seed}/{info_key}'] = value
    wandb.log(dict_to_log, step=step)


def evaluate_if_time_to(i, agent, eval_env, eval_returns, info, seeds):
    if i % FLAGS.eval_interval == 0:
        eval_stats = evaluate(agent, eval_env, FLAGS.eval_episodes, episode_length=1000)

        for j, seed in enumerate(seeds):
            eval_returns[j].append((i, eval_stats['return'][j]))
            if FLAGS.resets and FLAGS.random_amplitude_scaling:
                if FLAGS.critic_n == 10 and FLAGS.critic_m == 2:
                    np.savetxt(os.path.join(FLAGS.save_dir, '{}_{}_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step), f'{seed}.txt'),
                               eval_returns[j],
                               fmt=['%d', '%.1f'])
                else:
                    np.savetxt(os.path.join(FLAGS.save_dir, '{}_{}_ab_random_min_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step), f'{seed}.txt'),
                               eval_returns[j],
                               fmt=['%d', '%.1f'])
            elif not FLAGS.resets and FLAGS.random_amplitude_scaling:
                np.savetxt(os.path.join(FLAGS.save_dir, '{}_{}_ab_sp_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step), f'{seed}.txt'),
                           eval_returns[j],
                           fmt=['%d', '%.1f'])
            elif FLAGS.resets and not FLAGS.random_amplitude_scaling:
                np.savetxt(os.path.join(FLAGS.save_dir, '{}_{}_ab_ras_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step), f'{seed}.txt'),
                           eval_returns[j],
                           fmt=['%d', '%.1f'])
            elif not FLAGS.resets and not FLAGS.random_amplitude_scaling:
                np.savetxt(os.path.join(FLAGS.save_dir, '{}_{}_utd_{}'.format(FLAGS.env_name, 'redq', FLAGS.updates_per_step), f'{seed}.txt'),
                           eval_returns[j],
                           fmt=['%d', '%.1f'])
        log_multiple_seeds_to_wandb(i, eval_stats)


def restore_checkpoint_if_existing(path, agent, replay_buffer):
    if FLAGS.start_from_scratch:
        return 1, agent, replay_buffer, [[] for _ in range(FLAGS.num_seeds)], 0
    else:
        try:
            # Just to protect against agent/replay buffer failure.
            checkpoint_agent = copy.deepcopy(agent)
            checkpoint_agent.load_state(path)
            replay_buffer.load(path)
            with open(os.path.join(path, 'step'), 'r') as f:
                start_step = int(f.read())
            with open(os.path.join(path, 'update_count'), 'r') as f:
                update_count = int(f.read())
            # Load eval returns with pickle
            with open(os.path.join(path, 'eval_returns.pkl'), 'rb') as f:
                eval_returns = pickle.load(f)
            print(f'Loaded checkpoint from {path} at step {start_step}.')
            return start_step, checkpoint_agent, replay_buffer, eval_returns, update_count
        except:
            print("No valid checkpoint found. Starting from scratch.")
            return 1, agent, replay_buffer, [[] for _ in range(FLAGS.num_seeds)], 0


def save_checkpoint(path, step, agent, replay_buffer, eval_returns, update_count):
    agent.save_state(path)
    replay_buffer.save(path)
    with open(os.path.join(path, 'step'), 'w') as f:
        f.write(str(step))
    with open(os.path.join(path, 'eval_returns.pkl'), 'wb') as f:
        pickle.dump(eval_returns, f)
    with open(os.path.join(path, 'update_count'), 'w') as f:
        f.write(str(update_count))
    print("Saved checkpoint to {} at step {}".format(path, step))


def main(_):
    wandb.init(project='parallel_seeds')
    if FLAGS.resets and FLAGS.random_amplitude_scaling:
        if FLAGS.critic_n == 10 and FLAGS.critic_m == 2:
            os.makedirs(os.path.join(FLAGS.save_dir, '{}_{}_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step)), exist_ok=True)
        else:
            os.makedirs(os.path.join(FLAGS.save_dir, '{}_{}_ab_random_min_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step)), exist_ok=True)
    elif not FLAGS.resets and FLAGS.random_amplitude_scaling:
        os.makedirs(os.path.join(FLAGS.save_dir, '{}_{}_ab_sp_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step)), exist_ok=True)
    elif FLAGS.resets and not FLAGS.random_amplitude_scaling:
        os.makedirs(os.path.join(FLAGS.save_dir, '{}_{}_ab_ras_utd_{}'.format(FLAGS.env_name, 'scaleq', FLAGS.updates_per_step)), exist_ok=True)
    elif not FLAGS.resets and not FLAGS.random_amplitude_scaling:
        os.makedirs(os.path.join(FLAGS.save_dir, '{}_{}_utd_{}'.format(FLAGS.env_name, 'redq', FLAGS.updates_per_step)), exist_ok=True)

    env = make_env(FLAGS.env_name, FLAGS.seed, None, num_envs=FLAGS.num_seeds)
    eval_env = make_env(FLAGS.env_name, FLAGS.seed + 42, eval_episodes=FLAGS.eval_episodes, num_envs=FLAGS.num_seeds)

    np.random.seed(FLAGS.seed)
    random.seed(FLAGS.seed)

    # Kwards setup
    all_kwargs = FLAGS.flag_values_dict()
    all_kwargs.update(all_kwargs.pop('config'))
    kwargs = dict(FLAGS.config)
    algo = kwargs.pop('algo')
    if algo == 'scale_sac':
        Agent = ScaleSACLearner
    else:
        raise NotImplementedError

    print('before init agent, reset_interval is {}'.format(FLAGS.reset_interval))
    agent = Agent(FLAGS.seed,
                  env.observation_space.sample()[0, np.newaxis],
                  env.action_space.sample()[0, np.newaxis], num_seeds=FLAGS.num_seeds,
                  critic_n=FLAGS.critic_n, critic_m=FLAGS.critic_m,
                  reset_alpha=FLAGS.reset_alpha,
                  **kwargs)

    replay_buffer = ParallelReplayBuffer(env.observation_space, env.action_space.shape[-1],
                                         FLAGS.replay_buffer_size,
                                         num_seeds=FLAGS.num_seeds)
    observations, dones, rewards, infos = env.reset(), False, 0.0, {}
    start_step, agent, replay_buffer, eval_returns, update_count = restore_checkpoint_if_existing(FLAGS.save_dir,
                                                                                                  agent,replay_buffer)
    checkpointing_due = False
    for i in tqdm.tqdm(range(start_step, FLAGS.max_steps + 1),
                       smoothing=0.1,
                       disable=not FLAGS.tqdm):
        if i < FLAGS.start_training:
            actions = env.action_space.sample()
        else:
            actions = agent.sample_actions(observations)

        next_observations, rewards, dones, infos = env.step(actions)

        masks = env.generate_masks(dones, infos)

        replay_buffer.insert(observations, actions, rewards, masks, dones, next_observations)
        observations = next_observations

        if i % FLAGS.checkpoint_freq == 0:
            checkpointing_due = True
        checkpointing_due_now = checkpointing_due and dones[0]

        observations, dones = env.reset_where_done(observations, dones)

        if i >= FLAGS.start_training:
            batches = replay_buffer.sample_parallel_multibatch(FLAGS.batch_size, FLAGS.updates_per_step)
            # FIXME 20250725: add random amplitude scaling here
            if FLAGS.random_amplitude_scaling:
                z = random.uniform(FLAGS.ras_a, FLAGS.ras_b)  # default is [0.8, 1.2]
                # batches.observations = batches.observations * z
                # batches.next_observations = batches.next_observations * z
                batches = batches._replace(
                    observations=batches.observations * z,
                    next_observations=batches.next_observations * z
                )
            infos = agent.update(batches, num_updates=FLAGS.updates_per_step)
            # FIXME 20250724: in ScaleQ, we reset network every 2000 steps, so 'update_count' increases 1 every step
            # update_count += FLAGS.updates_per_step
            update_count += 1
            if i % FLAGS.log_interval == 0:
                log_multiple_seeds_to_wandb(i, infos)

        evaluate_if_time_to(i, agent, eval_env, eval_returns, infos, list(range(FLAGS.seed, FLAGS.seed+FLAGS.num_seeds)))

        # FIXME 20250724: in ScaleQ, we reset network every 2000 steps
        # if FLAGS.resets and update_count > FLAGS.reset_interval and i % FLAGS.eval_interval == 0:
        if FLAGS.resets and update_count > FLAGS.reset_interval:
            agent.reset()
            update_count = 0

        if checkpointing_due_now:
            save_checkpoint(FLAGS.save_dir, i, agent, replay_buffer, eval_returns, update_count)
            checkpointing_due = False


if __name__ == '__main__':
    app.run(main)
