import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import gym
from gym import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environments.rocketlander1 import RocketLander
from constants import LEFT_GROUND_CONTACT, RIGHT_GROUND_CONTACT

if __name__ == "__main__":

    # Environment settings (same as your simulation)
    settings = {
        'Side Engines': True,
        'Clouds': True,
        'Vectorized Nozzle': True,
        'Starting Y-Pos Constant': 1,
        'Initial Force': 'random'
    }

    # Initialize environment
    env = RocketLander(settings)

    # Optional sanity check (checks action & obs space correctness)
    check_env(env, warn=True)

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        tensorboard_log="./ppo_rocketlander_tensorboard/"
    )

    print("\n Starting training\n")
    model.learn(total_timesteps=245000)

    # Save trained model
    model.save("ppo_rocketlander")
    print("Trained model saved as ppo_rocketlander.zip")

    # Test the trained model
    obs = env.reset()
    print("\n Starting test run...\n")

    for _ in range(2000):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        env.render()
        if done:
            obs = env.reset()

    env.close()
    print("Test run complete!")