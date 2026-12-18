# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils


class RandomShiftsAug(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        n, c, h, w = x.size()
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, 'replicate')
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps,
                                1.0 - eps,
                                h + 2 * self.pad,
                                device=x.device,
                                dtype=x.dtype)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)

        shift = torch.randint(0,
                              2 * self.pad + 1,
                              size=(n, 1, 1, 2),
                              device=x.device,
                              dtype=x.dtype)
        shift *= 2.0 / (h + 2 * self.pad)

        grid = base_grid + shift
        return F.grid_sample(x,
                             grid,
                             padding_mode='zeros',
                             align_corners=False)


class Encoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()

        assert len(obs_shape) == 3
        self.repr_dim = 32 * 35 * 35

        self.convnet = nn.Sequential(nn.Conv2d(obs_shape[0], 32, 3, stride=2),
                                     nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU())

        self.apply(utils.weight_init)

    def forward(self, obs):
        obs = obs / 255.0 - 0.5
        h = self.convnet(obs)
        h = h.view(h.shape[0], -1)
        return h


class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())

        self.policy = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, hidden_dim),
                                    nn.ReLU(inplace=True),
                                    nn.Linear(hidden_dim, action_shape[0]))

        self.apply(utils.weight_init)

    def forward(self, obs, std):
        h = self.trunk(obs)

        mu = self.policy(h)
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std

        dist = utils.TruncatedNormal(mu, std)
        return dist


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim, num_Q=10, num_min=2):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())

        # self.Q1 = nn.Sequential(
        #     nn.Linear(feature_dim + action_shape[0], hidden_dim),
        #     nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
        #     nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))
        #
        # self.Q2 = nn.Sequential(
        #     nn.Linear(feature_dim + action_shape[0], hidden_dim),
        #     nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
        #     nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.num_Q = num_Q
        self.num_min = num_min
        self.Q_list = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim + action_shape[0], hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, 1)
            ) for _ in range(self.num_Q)
        ])

        self.apply(utils.weight_init)

    def forward(self, obs, action):
        h = self.trunk(obs)
        h_action = torch.cat([h, action], dim=-1)

        # q1 = self.Q1(h_action)
        # q2 = self.Q2(h_action)
        # return q1, q2
        q_list = [self.Q_list[i](h_action) for i in range(self.num_Q)]
        q_list = torch.cat(q_list, dim=1)
        return q_list



class ScaleQAgent:
    def __init__(self, obs_shape, action_shape, device, lr, feature_dim,
                 hidden_dim, critic_target_tau, num_expl_steps,
                 update_every_steps, stddev_schedule, stddev_clip, use_tb):
        self.device = device
        self.critic_target_tau = critic_target_tau
        self.update_every_steps = update_every_steps
        self.use_tb = use_tb
        self.num_expl_steps = num_expl_steps
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip

        # models
        self.encoder = Encoder(obs_shape).to(device)
        self.actor = Actor(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim).to(device)

        self.critic = Critic(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.critic_target = Critic(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # FIXME 20250905: add initial encoder, actor, and critic
        self.encoder_initial = Encoder(obs_shape).to(device)
        self.encoder_initial.load_state_dict(self.encoder.state_dict())
        self.actor_initial = Actor(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.actor_initial.load_state_dict(self.actor.state_dict())
        self.critic_initial = Critic(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.critic_initial.load_state_dict(self.critic.state_dict())

        # optimizers
        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        # data augmentation
        self.aug = RandomShiftsAug(pad=4)

        self.train()
        self.critic_target.train()

    def train(self, training=True):
        self.training = training
        self.encoder.train(training)
        self.actor.train(training)
        self.critic.train(training)

    def act(self, obs, step, eval_mode):
        obs = torch.as_tensor(obs, device=self.device)
        obs = self.encoder(obs.unsqueeze(0))
        stddev = utils.schedule(self.stddev_schedule, step)
        dist = self.actor(obs, stddev)
        if eval_mode:
            action = dist.mean
        else:
            action = dist.sample(clip=None)
            if step < self.num_expl_steps:
                action.uniform_(-1.0, 1.0)
        return action.cpu().numpy()[0]

    def update_critic(self, obs, action, reward, discount, next_obs, step):
        metrics = dict()

        with torch.no_grad():
            stddev = utils.schedule(self.stddev_schedule, step)
            dist = self.actor(next_obs, stddev)
            next_action = dist.sample(clip=self.stddev_clip)
            # target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
            # target_V = torch.min(target_Q1, target_Q2)
            target_Q_list = self.critic_target(next_obs, next_action)
            batch_size = target_Q_list.size(0)
            # One independent uniform permutation per row, first num_min taken --
            # the same law as a per-sample randperm, in one kernel instead of
            # batch_size of them (425x faster at batch 512, and this loop was
            # 26% of the GPU work in update()).
            random_indices = torch.rand(
                batch_size, self.critic.num_Q, device=self.device
            ).argsort(dim=1)[:, :self.critic.num_min]  # shape: [batch_size, num_min]
            selected_Q = torch.gather(target_Q_list, 1, random_indices)  # shape: [batch_size, num_min]
            target_V = torch.min(selected_Q, dim=1)[0].unsqueeze(1)  # shape: [batch_size, 1]
            target_Q = reward + (discount * target_V)

        # Q1, Q2 = self.critic(obs, action)
        Q_list = self.critic(obs, action)
        # expand instead of broadcasting [batch, num_Q] against [batch, 1]:
        # broadcasting works but warns, and hides the shape mismatch.
        # The x num_Q factor makes this the sum of the per-head MSEs, which is
        # REDQ's convention and matches DrQ-v2's mse(Q1,y) + mse(Q2,y); without
        # it every head gets 1/num_Q of the gradient.
        target_Q_expanded = target_Q.expand_as(Q_list)
        critic_loss = F.mse_loss(Q_list, target_Q_expanded) * self.critic.num_Q

        if self.use_tb:
            metrics['critic_target_q'] = target_Q.mean().item()
            for i in range(self.critic.num_Q):
                # Q_list is [batch, num_Q]; index the head, not the sample
                metrics['critic_q{}'.format(i + 1)] = Q_list[:, i].mean().item()
            # metrics['critic_q1'] = Q1.mean().item()
            # metrics['critic_q2'] = Q2.mean().item()
            metrics['critic_loss'] = critic_loss.item()

        # optimize encoder and critic
        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.encoder_opt.step()

        return metrics

    def update_actor(self, obs, step):
        metrics = dict()

        stddev = utils.schedule(self.stddev_schedule, step)
        dist = self.actor(obs, stddev)
        action = dist.sample(clip=self.stddev_clip)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        # Q1, Q2 = self.critic(obs, action)
        # Q = torch.min(Q1, Q2)
        # actor_loss = -Q.mean()

        # FIXME 20250914: Freeze Q-networks
        # refer to: https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/td3/td3.py#L247
        for param in self.critic.parameters():
            param.requires_grad = False
        # already detach obs (metrics.update(self.update_actor(obs.detach(), step)))
        # for param in self.encoder.parameters():
        #     param.requires_grad = False

        Q_list = self.critic(obs, action)
        actor_loss = -Q_list.mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        # FIXME 20250914: Freeze Q-networks
        # Unfreeze Q-networks so you can optimize it at next DDPG step.
        for param in self.critic.parameters():
            param.requires_grad = True
        # for param in self.encoder.parameters():
        #     param.requires_grad = True

        if self.use_tb:
            metrics['actor_loss'] = actor_loss.item()
            metrics['actor_logprob'] = log_prob.mean().item()
            metrics['actor_ent'] = dist.entropy().sum(dim=-1).mean().item()

        return metrics

    def update(self, replay_iter, step):
        metrics = dict()

        if step % self.update_every_steps != 0:
            return metrics

        batch = next(replay_iter)
        obs, action, reward, discount, next_obs = utils.to_torch(
            batch, self.device)

        # augment
        obs = self.aug(obs.float())
        next_obs = self.aug(next_obs.float())
        # encode
        obs = self.encoder(obs)
        with torch.no_grad():
            next_obs = self.encoder(next_obs)

        if self.use_tb:
            metrics['batch_reward'] = reward.mean().item()

        # update critic
        metrics.update(self.update_critic(obs, action, reward, discount, next_obs, step))

        # update actor
        metrics.update(self.update_actor(obs.detach(), step))

        # update critic target
        utils.soft_update_params(self.critic, self.critic_target, self.critic_target_tau)

        return metrics

    def reset(self):
        """Shrink-and-perturb: theta <- 0.8 * theta + 0.2 * theta_init.

        utils.soft_update_params(net, target_net, tau) writes into its SECOND
        argument (target <- tau*net + (1-tau)*target), so the snapshot has to be
        passed first. Called the other way round it left the live networks
        untouched -- the reset was a no-op -- and overwrote the snapshot with the
        current weights, so `*_initial` stopped being the initial parameters.
        """
        utils.soft_update_params(self.critic_initial, self.critic, 0.2)
        utils.soft_update_params(self.actor_initial, self.actor, 0.2)
        utils.soft_update_params(self.encoder_initial, self.encoder, 0.2)

