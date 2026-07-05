import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environments.rocketlander1 import RocketLander

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Rocket Lander Model Fine-Tuning Script")
    print("=" * 60)

    # 1. Environment settings (you can modify these to train on rougher terrain, wind, etc.)
    settings = {
        'Side Engines': True,
        'Clouds': True,
        'Vectorized Nozzle': True,
        'Starting Y-Pos Constant': 1,
        'Initial Force': 'random'
    }

    # Initialize environment
    env = RocketLander(settings)
    check_env(env, warn=True)

    # 2. Path to the pre-trained model you want to fine-tune
    base_model_path = "ppo_rocketlander"
    finetuned_model_path = "ppo_rocketlander_finetuned"

    if not os.path.exists(f"{base_model_path}.zip"):
        print(f"❌ Error: Could not find pre-trained model '{base_model_path}.zip'!")
        print("Please train a base model using train.py first.")
        sys.exit(1)

    print(f"\n📦 Loading base model from '{base_model_path}.zip'...")
    # Load model and attach the environment
    # Note: We can pass a lower learning rate for fine-tuning (e.g. 1e-4 instead of 3e-4)
    model = PPO.load(
        base_model_path,
        env=env,
        custom_objects={"learning_rate": 1e-4},
        tensorboard_log="./ppo_rocketlander_tensorboard/"
    )

    # 3. Fine-tune the model
    # reset_num_timesteps=False ensures timestep counting continues from previous run in TensorBoard
    finetune_timesteps = 100000
    print(f"\n🔥 Starting fine-tuning for {finetune_timesteps} timesteps...")
    print("Tip: You can monitor progress with TensorBoard using:")
    print("     tensorboard --logdir ./ppo_rocketlander_tensorboard/\n")

    model.learn(
        total_timesteps=finetune_timesteps,
        reset_num_timesteps=False,
        tb_log_name="PPO_finetune"
    )

    # 4. Save the fine-tuned model
    model.save(finetuned_model_path)
    print(f"\n✅ Fine-tuning complete! Model saved as '{finetuned_model_path}.zip'.\n")

    # 5. Quick verification / test run with the fine-tuned model
    print("Starting a test run with the fine-tuned model (press Ctrl+C to stop)...")
    obs = env.reset()
    for _ in range(1000):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        env.render()
        if done:
            obs = env.reset()

    env.close()
    print("Test run finished!")
