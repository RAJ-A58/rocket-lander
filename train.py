import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import gym
from gym import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environments.rocketlander1 import RocketLander
from constants import LEFT_GROUND_CONTACT, RIGHT_GROUND_CONTACT

class RocketLanderWrapper(gym.Env):
    def __init__(self, settings):
        super().__init__()
        self.env = RocketLander(settings)

        # Convert old gym spaces to gymnasium-compatible spaces
        if hasattr(self.env.action_space, "low"):
            self.action_space = spaces.Box(
                low=np.array(self.env.action_space.low, dtype=np.float32),
                high=np.array(self.env.action_space.high, dtype=np.float32),
                dtype=np.float32
            )
        else:
            self.action_space = self.env.action_space

        if hasattr(self.env.observation_space, "low"):
            self.observation_space = spaces.Box(
                low=np.array(self.env.observation_space.low, dtype=np.float32),
                high=np.array(self.env.observation_space.high, dtype=np.float32),
                dtype=np.float32
            )
        else:
            self.observation_space = self.env.observation_space

    def reset(self, **kwargs):
        obs = self.env.reset()
        # Gymnasium expects (obs, info)
        return obs, {}

    def step(self, action):
        result = self.env.step(action)
        # Handle both 4- and 5-element return signatures
        if len(result) == 4:
            obs, reward, done, info = result
            result = (obs, reward, done, False, info)
        obs, reward, done, truncated, info = result
        return obs, reward, done, truncated, info

    
    def render(self):
        self.env._render()

    def close(self):
        self.env.close()



if __name__ == "__main__":

    # Environment settings (same as your simulation)
    settings = {
        'Side Engines': True,
        'Clouds': True,
        'Vectorized Nozzle': True,
        'Starting Y-Pos Constant': 1,
        'Initial Force': 'random'
    }

    # Initialize wrapped environment
    env = RocketLanderWrapper(settings)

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
    obs, info = env.reset()
    print("\n Starting test run...\n")

    for _ in range(2000):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)
        env.render()
        if done:
            obs, info = env.reset()

    env.close()
    print("Test run complete!")