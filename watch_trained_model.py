import time
import numpy as np
import gym
from stable_baselines3 import PPO
from environments.rocketlander import RocketLander

# 🧠 Fix for OpenGL blank window bug in some terminals
import pyglet
pyglet.options["shadow_window"] = False


class RocketLanderWrapper(gym.Env):
    def __init__(self, settings):
        super().__init__()
        self.env = RocketLander(settings)

        self.action_space = self.env.action_space
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=self.env.observation_space.shape,
            dtype=np.float32
        )

    def reset(self):
        obs = self.env.reset()
        # Call render once after reset so window initializes correctly
        self.env.render(mode="human")
        return obs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return np.array(obs, dtype=np.float32), reward, done, info

    def render(self, mode="human"):
        frame = self.env.render(mode=mode)
        # Force pyglet event loop update (prevents blank window)
        try:
            import pyglet
            window = pyglet.app.windows[0] if pyglet.app.windows else None
            if window:
                window.switch_to()
                window.dispatch_events()
                window.flip()
        except Exception:
            pass
        return frame

    def close(self):
        self.env.close()


if __name__ == "__main__":
    settings = {
        'Side Engines': True,
        'Clouds': True,
        'Vectorized Nozzle': True,
        'Starting Y-Pos Constant': 1,
        'Initial Force': 'random',
    }

    test_env = RocketLanderWrapper(settings)
    model = PPO.load("ppo_rocketlander", env=test_env)

    obs = test_env.reset()
    total_reward = 0
    episode_count = 0

    print("\n🚀 Watching trained PPO Rocket Lander...\n")

    for step in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = test_env.step(action)
        total_reward += reward
        test_env.render()
        time.sleep(0.01)

        if done:
            episode_count += 1
            print(f"Episode {episode_count} finished. Total Reward: {total_reward:.2f}")
            obs = test_env.reset()
            total_reward = 0

    test_env.close()
