import gymnasium as gym
import numpy as np
from gymnasium import spaces
from hearts_gym.engine import HeartsEngine
from hearts_gym.envs import HeartsGame, Card

from random_bot import RandomBot
from heuristic_bot import HeuristicBot
from shoot_the_moon import STMBot

class HeartsEnvironment(gym.Env):
    OBSERVATION_SIZE = 478

    def __init__(self, opponents = None):
        super().__init__()
        self.opponents = tuple(opponents)
        self.action_space = spaces.Discrete(52)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(478,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.engine = HeartsEngine(seed=seed)
        self.observation = self.engine.reset()
        self.play_opponents()

        return self.encode(), {}

    def step(self, action):
        result = self.engine.step(action)
        self.observation = result.observation

        if not result.done:
            result = self.play_opponents()

        if self.observation is None:
            return (np.zeros(478, dtype=np.float32), -float(sum(result.final_scores[1:]) - result.final_scores[0]) / 26.0, True, False, {"final_scores": result.final_scores})

        return self.encode(), 0.0, False, False, {}

    def play_opponents(self):
        result = None

        while self.observation is not None and self.observation.player != 0:
            bot = self.opponents[self.observation.player - 1]
            action = bot.choose_action(self.observation)
            result = self.engine.step(int(action))
            self.observation = result.observation

        return result

    def action_masks(self):
        mask = np.zeros(52, dtype=bool)
        mask[list(self.observation.legal_actions)] = True

        return mask

    def encode(self):
        observation = self.observation

        hand = np.zeros(52, dtype=np.float32)
        hand[list(observation.hand)] = 1.0

        table = np.zeros((4, 52), dtype=np.float32)
        for player, card in observation.table:
            table[player, card] = 1.0

        collected = np.zeros((4, 52), dtype=np.float32)
        for player, cards in enumerate(observation.collected):
            collected[player, list(cards)] = 1.0  

        scores = (np.array(observation.scores, dtype=np.float32) + 10.0) / 36.0


        flags = np.array([observation.hearts_broken, observation.first_trick], dtype=np.float32)

        leader = np.zeros(4, dtype=np.float32)
        lead_player = observation.table[0][0] if observation.table else 0
        leader[lead_player] = 1.0

        return np.concatenate([hand, table.flatten(), collected.flatten(), scores, flags, leader])


player_0 = HeuristicBot()
env = HeartsEnvironment([RandomBot(), RandomBot(), RandomBot()])
observation, info = env.reset()
done = False

while not done:
    action = player_0.choose_action(env.observation)
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print("final Scores:", info["final_scores"])
print("reward:", reward)