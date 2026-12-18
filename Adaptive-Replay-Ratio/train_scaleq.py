import os

import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)

os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ['MUJOCO_GL'] = 'egl'

from pathlib import Path

import hydra
import numpy as np
import torch
from dm_env import specs

import dmc
import utils
from logger import Logger
from replay_buffer import ReplayBufferStorage, make_replay_loader
from video import TrainVideoRecorder, VideoRecorder

torch.backends.cudnn.benchmark = True


def make_agent(obs_spec, action_spec, cfg):
    cfg.obs_shape = obs_spec.shape
    cfg.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg)


class Workspace:
    def __init__(self, cfg):
        self.work_dir = Path.cwd()
        print(f'workspace: {self.work_dir}')

        self.cfg = cfg
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        self.setup()

        self.agent = make_agent(self.train_env.observation_spec(),
                                self.train_env.action_spec(),
                                self.cfg.agent)
        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0
        self._last_snapshot_frame = 0

    def setup(self):
        # create logger
        self.logger = Logger(self.work_dir, use_tb=self.cfg.use_tb)
        # create envs
        self.train_env = dmc.make(self.cfg.task_name, self.cfg.frame_stack,
                                  self.cfg.action_repeat, self.cfg.seed)
        self.eval_env = dmc.make(self.cfg.task_name, self.cfg.frame_stack,
                                 self.cfg.action_repeat, self.cfg.seed)
        # create replay buffer
        data_specs = (self.train_env.observation_spec(),
                      self.train_env.action_spec(),
                      specs.Array((1,), np.float32, 'reward'),
                      specs.Array((1,), np.float32, 'discount'))

        self.replay_storage = ReplayBufferStorage(data_specs,
                                                  self.work_dir / 'buffer')

        self.replay_loader = make_replay_loader(
            self.work_dir / 'buffer', self.cfg.replay_buffer_size,
            self.cfg.batch_size, self.cfg.replay_buffer_num_workers,
            self.cfg.save_snapshot, self.cfg.nstep, self.cfg.discount)
        self._replay_iter = None

        self.video_recorder = VideoRecorder(
            self.work_dir if self.cfg.save_video else None)
        self.train_video_recorder = TrainVideoRecorder(
            self.work_dir if self.cfg.save_train_video else None)


    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.action_repeat

    @property
    def replay_iter(self):
        if self._replay_iter is None:
            self._replay_iter = iter(self.replay_loader)
        return self._replay_iter

    def eval(self):
        step, episode, total_reward = 0, 0, 0
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)

        while eval_until_episode(episode):
            time_step = self.eval_env.reset()
            self.video_recorder.init(self.eval_env, enabled=(episode == 0))
            while not time_step.last():
                with torch.no_grad(), utils.eval_mode(self.agent):
                    action = self.agent.act(time_step.observation,
                                            self.global_step,
                                            eval_mode=True)
                time_step = self.eval_env.step(action)
                self.video_recorder.record(self.eval_env)
                total_reward += time_step.reward
                step += 1

            episode += 1
            self.video_recorder.save(f'{self.global_frame}.mp4')

        with self.logger.log_and_dump_ctx(self.global_frame, ty='eval') as log:
            log('episode_reward', total_reward / episode)
            log('episode_length', step * self.cfg.action_repeat / episode)
            log('episode', self.global_episode)
            log('step', self.global_step)

    def train(self):
        # predicates
        train_until_step = utils.Until(self.cfg.num_train_frames,
                                       self.cfg.action_repeat)
        seed_until_step = utils.Until(self.cfg.num_seed_frames,
                                      self.cfg.action_repeat)
        eval_every_step = utils.Every(self.cfg.eval_every_frames,
                                      self.cfg.action_repeat)

        episode_step, episode_reward = 0, 0
        time_step = self.train_env.reset()
        self.replay_storage.add(time_step)
        self.train_video_recorder.init(time_step.observation)
        metrics = None

        while train_until_step(self.global_step):
            if time_step.last():
                self._global_episode += 1
                self.train_video_recorder.save(f'{self.global_frame}.mp4')
                # wait until all the metrics schema is populated
                if metrics is not None:
                    # log stats
                    elapsed_time, total_time = self.timer.reset()
                    episode_frame = episode_step * self.cfg.action_repeat
                    with self.logger.log_and_dump_ctx(self.global_frame,
                                                      ty='train') as log:
                        log('fps', episode_frame / elapsed_time)
                        log('total_time', total_time)
                        log('episode_reward', episode_reward)
                        log('episode_length', episode_frame)
                        log('episode', self.global_episode)
                        log('buffer_size', len(self.replay_storage))
                        log('step', self.global_step)

                # reset env
                time_step = self.train_env.reset()
                self.replay_storage.add(time_step)
                self.train_video_recorder.init(time_step.observation)
                # try to save snapshot. Gated on frames rather than done every
                # episode: the payload is the agent plus its three Adam states,
                # a few hundred MB, and an episode is only ~1000 frames.
                if self.cfg.save_snapshot and (
                    self.global_frame - self._last_snapshot_frame
                    >= self.cfg.snapshot_every_frames
                ):
                    self.save_snapshot()
                    self._last_snapshot_frame = self.global_frame
                episode_step = 0
                episode_reward = 0

            # try to evaluate
            if eval_every_step(self.global_step):
                self.logger.log('eval_total_time', self.timer.total_time(),
                                self.global_frame)
                self.eval()

            # sample action
            with torch.no_grad(), utils.eval_mode(self.agent):
                action = self.agent.act(time_step.observation,
                                        self.global_step,
                                        eval_mode=False)

            # try to update the agent
            if not seed_until_step(self.global_step):
                for _iter in range(self.cfg.replay_ratio):
                    metrics = self.agent.update(self.replay_iter, self.global_step)
                self.logger.log_metrics(metrics, self.global_frame, ty='train')

                # TODO: reset agent every 2000 env steps
                if self._global_step % 2000 == 0:
                    self.agent.reset()
                    print('reset agent in {} steps'.format(self._global_step))

            # take env step
            time_step = self.train_env.step(action)
            episode_reward += time_step.reward
            self.replay_storage.add(time_step)
            self.train_video_recorder.record(time_step.observation)
            episode_step += 1
            self._global_step += 1

    def save_snapshot(self):
        snapshot = self.work_dir / 'snapshot.pt'
        keys_to_save = ['agent', 'timer', '_global_step', '_global_episode']
        payload = {k: self.__dict__[k] for k in keys_to_save}
        # Write to a temporary file and rename: a crash part-way through a
        # direct write leaves a truncated snapshot.pt, and the next launch
        # would fail to resume from a run that had days of progress in it.
        tmp = self.work_dir / 'snapshot.pt.tmp'
        with tmp.open('wb') as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        # Rotate one generation before installing the new file. Overwriting in
        # place already leaves exactly one snapshot, but then a snapshot that is
        # itself bad -- NaN weights from a diverged run, or a crash right after
        # saving -- leaves nothing to fall back to. Two files, never more: the
        # generation before last is overwritten here.
        prev = self.work_dir / 'snapshot_prev.pt'
        if snapshot.exists():
            os.replace(snapshot, prev)
        os.replace(tmp, snapshot)   # atomic on POSIX

    def _read_snapshot(self, path):
        # torch >= 2.6 defaults weights_only=True, which refuses the pickled
        # agent object; older versions do not accept the argument at all.
        try:
            return torch.load(path, map_location=self.device,
                              weights_only=False)
        except TypeError:
            return torch.load(path, map_location=self.device)

    def load_snapshot(self):
        """Newest snapshot first, falling back to the previous generation."""
        payload = None
        for path in (self.work_dir / 'snapshot.pt',
                     self.work_dir / 'snapshot_prev.pt'):
            if not path.exists():
                continue
            try:
                payload = self._read_snapshot(path)
                self._loaded_snapshot = path
                break
            except Exception as e:   # truncated, corrupt, or unpicklable
                print(f'snapshot {path.name} unreadable ({e}); trying older')
        if payload is None:
            raise RuntimeError(f'no readable snapshot in {self.work_dir}')
        for k, v in payload.items():
            self.__dict__[k] = v
        self._last_snapshot_frame = self.global_frame


@hydra.main(config_path='cfgs', config_name='scaleq_config')
def main(cfg):
    from train_scaleq import Workspace as W

    # setdefault, not assignment: a plain assignment overwrites whatever the
    # caller exported, and the CUDA driver reads this variable at its first
    # call -- i.e. after this line -- so `CUDA_VISIBLE_DEVICES=2 python
    # train_*.py` silently landed on physical GPU 0. Every run of a
    # multi-GPU sweep piled onto one card and OOMed.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    root_dir = Path.cwd()
    workspace = W(cfg)
    if (root_dir / 'snapshot.pt').exists() or \
       (root_dir / 'snapshot_prev.pt').exists():
        workspace.load_snapshot()
        print(f'resuming from {workspace._loaded_snapshot.name} at frame '
              f'{workspace.global_frame} (episode {workspace.global_episode})')
    workspace.train()


if __name__ == '__main__':
    main()
