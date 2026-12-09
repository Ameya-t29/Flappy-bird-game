import random
import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:   
    device = "cpu"  #=> runtime => change runtime => t4 GPU

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent():
    def __init__(self, param_set):
        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.minibatch_size = params["minibatch_size"]

        self.reward_thereshold = params["reward_thereshold"]
        self.network_sync_rate = params["network_sync_rate"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None  # will be initialized after the DQN is created(Adam)

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")


    def run(self, is_training=True, render=False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)

        num_states = env.observation_space.shape[0]  #input dim
        num_actions = env.action_space.n  #output dim

        policy_dqn = DQN(num_states, num_actions).to(device)


        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_actions).to(device)
            # copy the weights & bias from policy_dqn to target_dqn
            target_dqn.load_state_dict(policy_dqn.state_dict())

            step = 0

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr = self.alpha)
            best_reward = float("-inf")

        else:
            # Best policy load
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy_dqn.eval()  # set the model to evaluation mode


        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            episode_reward = 0
            terminated = False

            while (not terminated and episode_reward < self.reward_thereshold):
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()  # Explore
                    action = torch.tensor(action, dtype=torch.long, device=device)

                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()  # Exploit

                # Processing: terminated => done
                next_state, reward, terminated, _, _ = env.step(action.item())

                episode_reward += reward

                # Create Tensors
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)


                if is_training:
                    # Store the experience in replay memory
                    memory.append((state, action, next_state, reward, terminated))
                    step += 1

                    # train at every step once enough experience is collected
                    if len(memory) > self.minibatch_size:
                        # get sample
                        mini_batch = memory.sample(self.minibatch_size)

                        # Train the agent
                        self.optimize(mini_batch, policy_dqn, target_dqn)

                        # sync the networks
                        if step > self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            step = 0

                state = next_state

            if is_training:
                print(f"Episode={episode+1} with total reward: {episode_reward} & epsilon={epsilon}")

                # Epsilon decay
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                if episode_reward > best_reward:
                    log_msg = f"Best Reward = {episode_reward} for episode={episode+1}"

                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

            else:
                print(f"Episode={episode+1} with total reward: {episode_reward}")

            # env.close()  - manually stop

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # Get experiences => batch-wise train
        state, action, next_state, reward, termination = zip(*mini_batch)

        state = torch.stack(state)
        action = torch.stack(action)
        next_state = torch.stack(next_state)
        reward = torch.stack(reward)
        termination = torch.tensor(termination, dtype=torch.float, device=device)

        # Calculate target Q-values - if termnations=True => zero
        with torch.no_grad():
            target_q = reward + (1-termination) * self.gamma * target_dqn(next_state).max(dim=1)[0]  # ==> y-true

        # Calculate y_pred i.e Q-values for the current policy
        # pick only the Q-value of the action that was actually taken
        current_q = policy_dqn(state).gather(dim=1, index=action.unsqueeze(dim=1)).squeeze()  # ==> y-pred

        # loss = (y_true - y_pred)^2
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description="Train or test model.")
    parser.add_argument("hyperparameters", help="")
    parser.add_argument("--train", help="Training mode", action="store_true")
    args = parser.parse_args()


    dql = Agent(param_set = args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)