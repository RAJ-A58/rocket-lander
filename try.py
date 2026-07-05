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

obs = env.reset()
for step in range(300):  # run for ~10 seconds
    env.render()
    action = env.action_space.sample()  # random action
    obs, reward, done, info = env.step(action)

    if done:
        obs = env.reset()
    time.sleep(1/30)

env.close()
