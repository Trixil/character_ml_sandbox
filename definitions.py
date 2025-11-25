import numpy as np
import random
import torch
from torch import nn

# =========================================================
# DEFINITIONS.PY — Updated for Full Trait List
# =========================================================

# ---------------------------------------------------------
# 1. USER-DEFINED MINIMAL INPUT
# ---------------------------------------------------------

# You only enter personality overrides here.
PERSONALITY_SPEC = {
    "Nezuko": {
        "Reaction speed": 4,
        "Perception": 2,
        "Intelligence": 3,
        "Emotional Stability": 1,
        "Endurance": 4,
    },
    "Inosuke": {
        "Reaction speed": 3,
        "Perception": 2,
        "Intelligence": 1,
        "Emotional Stability": 1,
        "Endurance": 5,
    },
    "Zenitsu": {
        "Reaction speed": 4,
        "Perception": 2,
        "Intelligence": 3,
        "Emotional Stability": 1,
        "Endurance": 4,
    },
    "Shinobu": {
        "Reaction speed": 4,
        "Perception": 4,
        "Intelligence": 5,
        "Emotional Stability": 5,
        "Endurance": 2,
    },
}

MONSTER_SPEC = {
    "Slime": {
        "Reaction speed": 2,
        "Perception": 1,
        "Intelligence": 1,
        "Emotional stability": 5,
        "Endurance": 1
    }
}

MONSTER_ACTIONS = {
    "Slime": {"Melee attack", "Magic attack"}
}
STAT_OVERRIDES = {"Slime": {"HP": 60, "Armor effectiveness": 10}}
WEIGHT_OVERRIDES = {}

# ---------------------------------------------------------
# 2. DEFAULT VALUES (AUTO-FILL EVERYTHING ELSE)
# ---------------------------------------------------------


DEFAULT_PERSONALITY_TRAITS = {
    "Reaction speed": 1,
    "Perception": 1,
    "Intelligence": 1,
    "Emotional Stability": 1,
    "Endurance": 1,
}


HP_MIN = 0          # HP min
HP_MAX = 30         # HP max
STM_MIN = 0         # stamina min 
STM_MAX = 5         # stamina max
MAN_MIN = 0         # mana min
MAN_MAX = 5         # mana max
RAT_MIN = 0         # ration min
RAT_MAX = 3         # ration max
HPO_MIN = 0         # health potion min
HPO_MAX = 3         # health  potion max
MPO_MIN = 0         # magic potion  min
MPO_MAX = 3         # magic potion max
SHP_MIN = 1         # sharpness min
SHP_MAX = 5         # sharpness max
ARM_MIN = 1         # armor min
ARM_MAX = 20      # armor  max
MAP_MIN = 1         # magic  proficiency min
MAP_MAX = 20      # magic  proficiency  max      
MEP_MIN = 1         # melee proficiency min
MEP_MAX = 20      # melee proficiency max
TRAIT_MAX = 5
MAR_MIN = 1
MAR_MAX = 20

DEFAULT_STATS = {
    "HP": HP_MAX,
    "Melee proficiency": MEP_MIN,         # 1-infinity
    "Magic proficiency": MAP_MIN,         # 1-infinity
    "Armor effectiveness": ARM_MIN,       #1-infinity
    "Melee weapon sharpness": SHP_MIN,    # 1-5
    "Magic potions": MPO_MAX,  # 0-3
    "Health potions": HPO_MAX,  # 0-3
    "Rations": RAT_MAX,  # 0-3
    "Mana": MAN_MAX,          # 0-5
    "Stamina": STM_MAX,       # 0-5
    "Magic resistance": MAR_MIN       # 1-20
}


HPO_RECOVER = 15       # magic potion heal
MPO_RECOVER = 5       # magic potion heal
RAT_RECOVER = 5       # ration stamina recover

# penalties
rewards = {
    "miss": -2,
    "hit": +1,
    "crit": 2,
    "user_death": -5,
    "target_death": 4,
    "use_hp_potion": -0.25,
    "use_magic_potion": -0.25, 
    "use_ration": -0.25,
    "evasion_fail": -0.5,
    "evasion_pass": 0.5,
    "damage_base": -3
}

# equation constants
k_SPD = 3 
k_STB = 0.3
k_CRIT = 0.1
k_EVA = 1

def melee_attack_check(stats):
    return not stats["Stamina"] == 0

def magic_attack_check(stats):
    return not stats["Mana"] == 0

def magic_potion_check(stats):
    return not stats["Magic potions"] == 0

def ration_check(stats):
    return not stats["Rations"] == 0

def health_potion_check(stats):
    return not stats["Health potions"] == 0

def guard_check(stats):
    return True

def evade_check(stats):
    return True

def melee_attack_execute(actor_state, target_state):

    actor = actor_state["Stats"] | actor_state["Personality"]
    target = target_state["Stats"] | target_state["Personality"]
    
    is_actor_player = int(actor_state["Type"] == "Player") 
    is_target_player = int(target_state["Type"] == "Player")

    HIT      = (k_SPD*actor["Reaction speed"] / (k_SPD*actor["Reaction speed"] + target["Reaction speed"])) - (1-actor["HP"]/HP_MAX)*(TRAIT_MAX + 1 - actor["Emotional Stability"])/TRAIT_MAX

    total_reward = 0
    if random.random() > HIT:
        total_reward += rewards["miss"]*is_actor_player
        return {"Reward": total_reward}
    else:
        total_reward += rewards["hit"]*is_actor_player
        DMG_MEL  = actor["Melee proficiency"]/target["Armor effectiveness"] + actor["Melee weapon sharpness"]*(actor["Stamina"]/STM_MAX)
        CRIT_chance    = k_CRIT*actor["Perception"] / (k_CRIT*actor["Perception"] + target["Perception"])
        if random.random() < CRIT_chance:
            DMG = (3 + 2*(actor["Intelligence"]/TRAIT_MAX))*DMG_MEL
            total_reward += rewards["crit"]*is_actor_player
        else:
            DMG = DMG_MEL
        
        total_reward += is_target_player*rewards["damage_base"]*(DMG/target["HP"])

        if target["HP"] - DMG <= 0:
            total_reward += rewards["target_death"]*is_actor_player
        return {"Reward": total_reward, "Status change": {"Target": {"HP": -DMG, "Stamina": -1}}}
    
def magic_attack_execute(actor_state, target_state):

    actor = actor_state["Stats"] | actor_state["Personality"]
    target = target_state["Stats"] | target_state["Personality"]
    
    HIT      = (k_SPD*actor["Reaction speed"] / (k_SPD*actor["Reaction speed"] + target["Reaction speed"])) - (1-actor["HP"]/HP_MAX)*(TRAIT_MAX + 1 - actor["Emotional Stability"])/TRAIT_MAX

    is_actor_player = int(actor_state["Type"] == "Player") 
    is_target_player = int(target_state["Type"] == "Player")

    total_reward = 0
    if random.random() > HIT:
        total_reward += rewards["miss"]*is_actor_player
        return {"Reward": total_reward}
    else:
        total_reward += rewards["hit"]*is_actor_player
        res_offset = 3
        DMG_MAG  = (actor["Magic proficiency"] + actor["Mana"])/(target["Magic resistance"] + res_offset)
        CRIT_chance    = k_CRIT*actor["Perception"] / (k_CRIT*actor["Perception"] + target["Perception"])
        if random.random() < CRIT_chance:
            DMG = (3 + 2*(actor["Intelligence"]/TRAIT_MAX))*DMG_MAG
            total_reward += rewards["crit"]*is_actor_player
        else:
            DMG = DMG_MAG
        
        total_reward += is_target_player*rewards["damage_base"]*(DMG/target["HP"])

        if target["HP"] - DMG <= 0:
            total_reward += rewards["target_death"]*is_actor_player
        
        return {"Reward": total_reward, "Status change": {"Target": {"HP": -DMG}, "Actor": {"Mana": -1}}}
    

def magic_potion_execute(actor, target=None):
    if target==None:
        target = actor
    
    total_reward = rewards["use_magic_potion"]
    return{"Reward": total_reward, "Status change": {"Actor": {"Mana": MPO_RECOVER, "Magic potions": 0}}} ## IMMORTAL CONDITION

def ration_execute(actor, target=None):
    if target==None:
        target = actor
    
    total_reward = rewards["use_ration"]
    return{"Reward": total_reward, "Status change": {"Actor": {"Stamina": RAT_RECOVER, "Rations": 0}}} ## IMMORTAL CONDITION

def health_potion_execute(actor, target=None):
    if target==None:
        target = actor
    
    total_reward = rewards["use_hp_potion"]
    return{"Reward": total_reward, "Status change": {"Actor": {"HP": HPO_RECOVER, "Health potions": 0}}}  ## IMMORTAL CONDITION

def guard_execute(actor_state, target_state):

    actor = actor_state["Stats"] | actor_state["Personality"]
    target = target_state["Stats"] | target_state["Personality"]
    
    is_actor_player = int(actor_state["Type"] == "Player") 

    total_reward = 0
    if target_state["Next action"] == "Melee attack":
        outcome = melee_attack_execute(actor_state, target_state)
        if "Status change" in outcome:
            DMG_MEL = outcome["Status change"]["Target"]["HP"]
            DMG = (1 - target["Endurance"]/TRAIT_MAX)*DMG_MEL 
        else:
            DMG = 0
    else:
        outcome = magic_attack_execute(actor_state, target_state)
        if "Status change" in outcome:
            DMG_MAG = outcome["Status change"]["Target"]["HP"]
            DMG = (1 - target["Endurance"]/TRAIT_MAX)*DMG_MAG
        else:
            DMG = 0

    total_reward += rewards["user_death"]*(is_actor_player and actor["HP"] - DMG <= 0)

    return {"Reward": total_reward, "Status change": {"Actor": {"HP": -DMG}}}
        
def evade_execute(actor_state, target_state):

    actor = actor_state["Stats"] | actor_state["Personality"]
    target = target_state["Stats"] | target_state["Personality"]
    
    is_actor_player = int(actor_state["Type"] == "Player") 
    is_target_player = int(target_state["Type"] == "Player")

    total_reward = 0
    EVA =   (k_EVA*actor["Reaction speed"] / (k_EVA*actor["Reaction speed"] + target["Reaction speed"]))

    if random.random() > EVA:
        total_reward += rewards["evasion_fail"]

        if target_state["Next action"] == "Melee attack":
            outcome = melee_attack_execute(target, actor)
            if "Status change" in outcome:
                DMG = outcome["Status change"]["Target"]["HP"]
            else:
                DMG = 0
        else:
            outcome = magic_attack_execute(target_state, actor_state)
            if "Status change" in outcome:
                DMG = outcome["Status change"]["Target"]["HP"]
            else:
                DMG = 0
    else:
        total_reward += rewards["evasion_pass"]*(is_actor_player)
        DMG = 0
    
    if actor["HP"] - DMG <= 0 and is_actor_player:
        total_reward += rewards["user_death"]

    return {"Reward": total_reward, "Status change": {"Actor": {"HP": -DMG}}}

MASTER_ACTION_TABLE = {
    "Melee attack": {
        "condition": melee_attack_check, 
        "execute": melee_attack_execute},
    "Magic attack": {
        "condition": magic_attack_check,
        "execute": magic_attack_execute},
    "Use magic potion": {
        "condition": magic_potion_check,
        "execute": magic_potion_execute},
    "Use ration": {
        "condition": ration_check,
        "execute": ration_execute},
    "Use health potion": {
        "condition": health_potion_check,
        "execute": health_potion_execute},
    "Guard": {
        "condition": guard_check,
        "execute": guard_execute},      # lump  guard  into "delayed actions" category in serial execution of command  and action phase
    "Evade": {
        "condition": evade_check,
        "execute": evade_execute}
}

# last 5 actions, 7 available actions total = 35 one-hot encoded
# mana, stamina, potion, ration, sharpness, melee, magic, armor = 35 + 9 = 44 features, 44 weights

action_hist_count = 5
num_actions = len(MASTER_ACTION_TABLE)
feature_count = action_hist_count*num_actions + len(DEFAULT_STATS)

# ---------------------------------------------------------
# 3. AUTO-GENERATION HELPERS
# ---------------------------------------------------------

def merge_dict(default, override):
    """Return a new dict with defaults overwritten by provided values."""
    out = default.copy()
    if override:
        out.update(override)
    return out

# ---------------------------------------------------------
# 4. BUILD COMPLETE AGENT STATES
# ---------------------------------------------------------

def build_agents():
    agents = {}

    names = list(PERSONALITY_SPEC.keys())

    for name in names:

        # Personality block
        personality = merge_dict(
            DEFAULT_PERSONALITY_TRAITS,
            PERSONALITY_SPEC.get(name)
        )

        # Personality block
        stats = merge_dict(
            DEFAULT_STATS,
            STAT_OVERRIDES.get(name)
        )

        # Final assembly
        agents[name] = {
            "Personality": personality,
            "Stats": stats,
            "Next action": None,
            "Target": None,
            "Type": "Player",
            "Log": [None, None, None, None, None]
        }

    return agents

def build_targets():
    targets = {}

    names = list(MONSTER_SPEC.keys())

    for name in names:

        # Personality block
        personality = merge_dict(
            DEFAULT_PERSONALITY_TRAITS,
            PERSONALITY_SPEC.get(name)
        )

        # Personality block
        stats = merge_dict(
            DEFAULT_STATS,
            STAT_OVERRIDES.get(name)
        )

        actions = MONSTER_ACTIONS[name]

        # Final assembly
        targets[name] = {
            "Personality": personality,
            "Stats": stats,
            "Next action": None,
            "Target": None,
            "Type": "NPC",
            "Allowed actions": actions
        }

    return targets

N1 = 16
N2 = 16
N3 = num_actions
class neural_network(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(feature_count, N1),
            nn.ReLU(),
            nn.Linear(N1, N2),
            nn.ReLU(),
            nn.Linear(N2, num_actions),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

learning_rate = 1e-3

# Build on import
AGENTS = build_agents()
TARGETS = build_targets()
REWARDS = rewards
NEURAL_NETWORK = neural_network
ACTION_NAMES = list(MASTER_ACTION_TABLE.keys())