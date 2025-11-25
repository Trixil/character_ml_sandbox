import numpy as np
import os
import definitions
import random
from scipy.interpolate import interp2d
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch import nn

torch.autograd.set_detect_anomaly(True)


def print_timestep_actions(waifus, time):
    # gather each agent's action at this timestep
    entries = []

    for name, data in waifus.items():
        log = data["Log"]
        if time in log:
            act = log[time]["Action"]
            tgt = log[time]["Target"]
            entry = f"{name}: {act} → {tgt}"
        else:
            entry = f"{name}: (no action)"

        entries.append(entry)

    # print them side-by-side
    print(" | ".join(entries))

def store_weights(stored_weights, layer1, layer2, layer3, t_idx):
    #stored_weights = {waifu_name: [layer1.clone(), layer2.clone(), layer3.clone()] for waifu_name in waifus.keys()}
    stored_weights[0][:,:,t_idx] = np.array(layer1.detach().numpy())
    stored_weights[1][:,:,t_idx] = np.array(layer2.detach().numpy())
    stored_weights[2][:,:,t_idx] = np.array(layer3.detach().numpy())

    return stored_weights

timesteps = 200
noise_mag = 0.1
step_pause = 0
waifus = definitions.AGENTS
monsters = definitions.TARGETS
master_action_table = definitions.MASTER_ACTION_TABLE
rewards = definitions.REWARDS
neural_network = definitions.NEURAL_NETWORK()

immediate_actions = {}
delayed_actions = {}
monster = monsters["Slime"]
alive_waifus = waifus
dead_waifus = {}
brains = {waifu_name: definitions.NEURAL_NETWORK() for waifu_name in waifus.keys()}
optimizers = {waifu_name: torch.optim.SGD(brains[waifu_name].parameters(), lr=definitions.learning_rate) for waifu_name in waifus.keys()}
pred_action_prob = {waifu_name: 0 for waifu_name in waifus.keys()}

layer1 = np.zeros((definitions.N1, definitions.feature_count, timesteps))
layer2 = np.zeros((definitions.N2, definitions.N1, timesteps))
layer3 = np.zeros((definitions.N3, definitions.N2, timesteps))

stored_weights = {waifu_name: [layer1, layer2, layer3] for waifu_name in waifus.keys()}

for t_idx in range(0, timesteps):
    # 1. if in combat (assume always for now), let the target execute their action. here, we also execute the delayed actions, such as guarding and evading.
    monster_action = random.choice(list(monster["Allowed actions"]))

    for alive_waifu_name, alive_waifu in alive_waifus.items():

        total_reward = 0
        if alive_waifu["Next action"] == "Guard" or alive_waifu["Next action"] == "Evade":
            outcome = master_action_table[alive_waifu["Next action"]]["execute"](alive_waifu, monster)
            waifus[alive_waifu_name]["Stats"]["HP"] += outcome["Status change"]["Actor"]["HP"]
        else:
            continue

        if "Status change" in outcome and "Target" in outcome["Status change"]:
            waifus[alive_waifu_name]["Stats"]["HP"] += outcome["Status change"]["Target"]["HP"]
                
        if waifus[alive_waifu_name]["Stats"]["HP"] < 0:
            waifus[alive_waifu_name]["Stats"]["HP"] = definitions.HP_MAX                        ## IMMORTAL CONDITION

        # at this point, the model should have already been propagated forward because the calculation of the pmf and selection of the action is performed at the end of the timestep. then, at this point, it  is a matter of 
        if total_reward != 0:
            # 1. calculating the loss function
            loss = pred_action_prob[alive_waifu_name] * total_reward

            # 2. backpropagating it.
            optimizers[alive_waifu_name].zero_grad()
            loss.backward()
            optimizers[alive_waifu_name].step()
            
        stored_weights[waifu_name] = store_weights(stored_weights[waifu_name], brains[waifu_name].linear_relu_stack[0].weight, brains[waifu_name].linear_relu_stack[2].weight, brains[waifu_name].linear_relu_stack[4].weight, t_idx)

        waifus[alive_waifu_name]["Log"].append(waifus[alive_waifu_name]["Next action"])
        waifus[alive_waifu_name]["Next action"] = None
        
    # execute the actions for  everyone else
    for alive_waifu_name, alive_waifu in alive_waifus.items():
        
        if alive_waifu["Next action"] == None:
            continue

        total_reward = 0
        outcome = master_action_table[alive_waifu["Next action"]]["execute"](alive_waifu, monster)
        if "Status change" in outcome:
            if "Actor" in outcome["Status change"]:
                for stat_name in outcome["Status change"]["Actor"].keys():
                    waifus[alive_waifu_name]["Stats"][stat_name] += outcome["Status change"]["Actor"][stat_name]
            
            if "Target" in outcome["Status change"]:
                for stat_name in outcome["Status change"]["Target"].keys():
                    monster["Stats"][stat_name] += outcome["Status change"]["Target"][stat_name]
                
                if monster["Stats"]["HP"] <= 0:
                    monster["Stats"]["HP"] = monsters["Slime"]["Stats"]["HP"] + 30                  ## IMMORTAL CONDITIION
                
            if waifus[alive_waifu_name]["Stats"]["HP"] <= 0:
                total_reward += rewards["user_death"]
                waifus[alive_waifu_name]["Stats"]["HP"] = definitions.HP_MAX                        ## IMMORTAL CONDITION

        total_reward += outcome["Reward"]
        if total_reward != 0:
        # 1. calculating the loss function
            loss = pred_action_prob[alive_waifu_name] * total_reward

            # 2. backpropagating it.
            optimizers[alive_waifu_name].zero_grad()
            loss.backward()
            optimizers[alive_waifu_name].step()
    
            stored_weights[waifu_name] = store_weights(stored_weights[waifu_name], brains[waifu_name].linear_relu_stack[0].weight, brains[waifu_name].linear_relu_stack[2].weight, brains[waifu_name].linear_relu_stack[4].weight, t_idx)

        waifus[alive_waifu_name]["Log"].append(waifus[alive_waifu_name]["Next action"])
        waifus[alive_waifu_name]["Next action"] = None
    
    # i have one neural network for each agent. here, i call
    # 2. after executing delayed actions, dole out rewards and stat changes

    for waifu_name, waifu in alive_waifus.items():
        # 1. calculate all x-inputs. currently,
        # last 5 actions, 7 available actions total = 35 one-hot encoded
        # mana, stamina, potion, ration, sharpness, melee, magic, armor = 35 + 8 = 43 features, 43 weights

        nn_inputs = []
        for last_action_idx in range(0, definitions.action_hist_count):
            for avail_action_idx, avail_action_name in enumerate(master_action_table.keys()):
                nn_inputs.append(float(waifu["Log"][len(waifu["Log"]) - last_action_idx - 1] == avail_action_name))

        for stat_name in definitions.DEFAULT_STATS.keys():
            nn_inputs.append(waifu["Stats"][stat_name])

        nn_inputs = torch.tensor(nn_inputs, dtype=torch.float32).unsqueeze(0)
        logits = brains[waifu_name](nn_inputs)
        pred_probab = torch.softmax(logits, dim=1)

        avail_action_mask = []
        for avail_action_idx, (avail_action_name, avail_action) in enumerate(master_action_table.items()):
            avail_action_mask.append(int(avail_action["condition"](waifu["Stats"])))
        
        avail_action_mask = torch.tensor(avail_action_mask, requires_grad=False)
        pred_probab = pred_probab * avail_action_mask
        pred_probab = pred_probab / pred_probab.sum(dim=1)
        pred_probab = torch.where(pred_probab == 0, torch.tensor(1e-8, device=pred_probab.device), pred_probab)

        pred_action_idx = torch.multinomial(pred_probab, num_samples=1).item()
        p_action = pred_probab[0, pred_action_idx]
        log_p = -torch.log(p_action)

        pred_action_prob[waifu_name] = log_p.clone()        # ✔️ allowed

        waifus[waifu_name]["Next action"] = list(master_action_table.keys())[pred_action_idx]

for waifu_name, waifu in waifus.items():
    waifu_log = np.array(waifu["Log"])
    log_mask = np.zeros(len(waifu_log), dtype=int)

    for action_idx, action_name in enumerate(master_action_table.keys()):
        log_mask[waifu_log == action_name] = action_idx

    plt.figure(figsize=(6,6))
    plt.plot(np.arange(len(log_mask)), log_mask, marker="o", linestyle="None",   markersize=14)

    plt.yticks(np.arange(len(definitions.ACTION_NAMES)), definitions.ACTION_NAMES)

    plt.xlabel("Turn number")
    plt.ylabel("Action index")
    plt.title(waifu_name)

    plt.show()

for waifu_idx, (waifu_name, weights) in enumerate(stored_weights.items()):

    fig, axs = plt.subplots(1, 3, figsize=(12,4))
    fig.suptitle('Neural network for ' + waifu_name)

    plt.show(block=False)

    for t_idx in range(0,timesteps, 50):
        axs[0].clear()
        axs[0].imshow(weights[0][:,:,t_idx])
        axs[0].set_title('Layer 1')

        axs[1].clear()
        axs[1].imshow(weights[1][:,:,t_idx])
        axs[1].set_title('Layer 2')

        axs[2].clear()
        axs[2].imshow(weights[2][:,:,t_idx])
        axs[2].set_title('Layer 3')

        fig.canvas.draw()   # force redraw
        plt.pause(0.01)


print('uwu')