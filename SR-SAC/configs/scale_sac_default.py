import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.algo = 'scale_sac'

    config.actor_lr = 3e-4
    config.critic_lr = 3e-4
    config.temp_lr = 3e-4

    config.hidden_dims = (256, 256)

    config.discount = 0.99

    config.tau = 0.005

    config.init_temperature = 1.0
    config.target_entropy = None

    # config.critic_n = 10
    # config.critic_m = 2

    return config
