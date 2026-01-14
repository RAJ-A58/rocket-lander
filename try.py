import time
from environments.rocketlander1 import RocketLander

lander_settings = {
    'Side Engines': True,
    'Clouds': True,
    'Vectorized Nozzle': True,
    'Starting Y-Pos Constant': 1,
    'Initial Force': 'random'
}

env = RocketLander(settings=lander_settings)

obs, info = env.reset() if isinstance(env.reset(), tuple) else (env.reset(), {})
for step in range(300):  # run for ~10 seconds
    env.render()
    action = env.action_space.sample()  # random action
    result = env.step(action)

    # Handle Gymnasium and Gym
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        done = terminated or truncated
    else:
        obs, reward, done, info = result

    if done:
        obs, info = env.reset() if isinstance(env.reset(), tuple) else (env.reset(), {})
    time.sleep(1/30)

env.close()
