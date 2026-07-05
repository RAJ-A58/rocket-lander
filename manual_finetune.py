import os
import sys
import argparse
import numpy as np
import gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environments.rocketlander1 import RocketLander

def parse_args():
    parser = argparse.ArgumentParser(description="Manual Fine-Tuning with TensorBoard Feedback")
    parser.add_argument("--model-in", type=str, default="ppo_rocketlander", help="Base model to load (without .zip)")
    parser.add_argument("--model-out", type=str, default="ppo_rocketlander_finetuned", help="Output model filename (without .zip)")
    parser.add_argument("--timesteps", type=int, default=50000, help="Number of timesteps to train in this loop")
    
    # Tunable Hyperparameters based on TensorBoard graphs
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (Tune down if approx_kl spikes or clip_fraction is high)")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy coefficient (Increase if entropy_loss drops to 0 too fast / agent stops exploring)")
    parser.add_argument("--clip-range", type=float, default=0.2, help="PPO clip range (Tune down to 0.1 if policy updates are unstable)")
    parser.add_argument("--n-epochs", type=int, default=10, help="Number of epochs per update (Increase if explained_variance is low/negative)")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    
    return parser.parse_args()

def print_tensorboard_cheatsheet():
    print("\n" + "="*70)
    print("📊 TENSORBOARD GRAPH CHEAT-SHEET FOR MANUAL FINE-TUNING")
    print("="*70)
    print("While running `tensorboard --logdir ./ppo_rocketlander_tensorboard/`, watch:")
    print(" 1. train/approx_kl & train/clip_fraction:")
    print("    • If approx_kl > 0.05 or clip_fraction > 0.3 -> Policy changes too fast!")
    print("      👉 ACTION: Decrease --lr (e.g. to 5e-5 or 1e-5) or decrease --clip-range to 0.1.")
    print(" 2. train/entropy_loss:")
    print("    • If it reaches 0 -> Agent stopped exploring and got stuck in a local minimum.")
    print("      👉 ACTION: Increase --ent-coef (e.g. to 0.03 or 0.05) to encourage random trial/error.")
    print(" 3. train/explained_variance:")
    print("    • If negative or near 0 -> Critic cannot predict reward values correctly.")
    print("      👉 ACTION: Increase --n-epochs (e.g. to 15 or 20) or check reward shaping in constants.py.")
    print(" 4. rollout/ep_rew_mean & rollout/ep_len_mean:")
    print("    • If ep_len_mean is maxing out without landing -> Rocket learned to hover to avoid crash penalty!")
    print("      👉 ACTION: Adjust fuel cost or step penalty in constants.py.")
    print("="*70 + "\n")

if __name__ == "__main__":
    args = parse_args()
    
    print_tensorboard_cheatsheet()
    
    print("=" * 60)
    print(f"🛠️ Starting Manual Fine-Tuning Session")
    print("=" * 60)
    print(f" Input Model      : {args.model_in}.zip")
    print(f" Output Model     : {args.model_out}.zip")
    print(f" Timesteps        : {args.timesteps}")
    print(f" Learning Rate    : {args.lr}")
    print(f" Entropy Coef     : {args.ent_coef}")
    print(f" Clip Range       : {args.clip_range}")
    print(f" Epochs / Batch   : {args.n_epochs} / {args.batch_size}")
    print("=" * 60)

    if not os.path.exists(f"{args.model_in}.zip"):
        print(f"❌ Error: Model '{args.model_in}.zip' does not exist!")
        sys.exit(1)

    # Initialize environment
    settings = {
        'Side Engines': True,
        'Clouds': True,
        'Vectorized Nozzle': True,
        'Starting Y-Pos Constant': 1,
        'Initial Force': 'random'
    }
    env = RocketLander(settings)
    check_env(env, warn=True)

    # Load model with custom hyperparameters for manual fine-tuning
    custom_objects = {
        "learning_rate": args.lr,
        "ent_coef": args.ent_coef,
        "clip_range": args.clip_range,
        "n_epochs": args.n_epochs,
        "batch_size": args.batch_size
    }
    
    print(f"\n📦 Loading '{args.model_in}.zip' with your manual hyperparameter tweaks...")
    model = PPO.load(
        args.model_in,
        env=env,
        custom_objects=custom_objects,
        tensorboard_log="./ppo_rocketlander_tensorboard/"
    )

    print(f"\n🔥 Running training loop for {args.timesteps} steps...")
    model.learn(
        total_timesteps=args.timesteps,
        reset_num_timesteps=False,  # Keep TensorBoard graphs continuous!
        tb_log_name="PPO_manual_tune"
    )

    model.save(args.model_out)
    print(f"\n✅ Saved manual fine-tuned model to '{args.model_out}.zip'!")
    
    print("\nStarting quick visual test run (Ctrl+C to stop)...")
    obs = env.reset()
    try:
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            env.render()
            if done:
                obs = env.reset()
    except KeyboardInterrupt:
        print("\nTest run stopped by user.")
    finally:
        env.close()
