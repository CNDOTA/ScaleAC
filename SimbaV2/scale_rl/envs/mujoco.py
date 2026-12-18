import gymnasium as gym

MUJOCO_ALL = [
    "HalfCheetah-v4",
    "Hopper-v4",
    "Walker2d-v4",
    "Ant-v4",
    "Humanoid-v4",
]

MUJOCO_V5 = [
    "HalfCheetah-v5",
    "Hopper-v5",
    "Walker2d-v5",
    "Ant-v5",
    "Humanoid-v5",
]

# v5 reference scores are carried over from v4; they are not used in the
# training or evaluation path (get_normalized_score only supports d4rl),
# so they only matter if v5 results are normalized against them later.
MUJOCO_RANDOM_SCORE = {
    "HalfCheetah-v4": -289.415,
    "Hopper-v4": 18.791,
    "Walker2d-v4": 2.791,
    "Ant-v4": -70.288,
    "Humanoid-v4": 120.423,
    "HalfCheetah-v5": -289.415,
    "Hopper-v5": 18.791,
    "Walker2d-v5": 2.791,
    "Ant-v5": -70.288,
    "Humanoid-v5": 120.423,
}

MUJOCO_TD3_SCORE = {
    "HalfCheetah-v4": 10574,
    "Hopper-v4": 3226,
    "Walker2d-v4": 3946,
    "Ant-v4": 3942,
    "Humanoid-v4": 5165,
    "HalfCheetah-v5": 10574,
    "Hopper-v5": 3226,
    "Walker2d-v5": 3946,
    "Ant-v5": 3942,
    "Humanoid-v5": 5165,
}


def make_mujoco_env(
    env_name: str,
    seed: int,
) -> gym.Env:
    env = gym.make(env_name, render_mode="rgb_array")

    return env
