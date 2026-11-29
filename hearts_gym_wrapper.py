import gymnasium as gym
import numpy as np
from gymnasium import spaces
from hearts_gym.engine import HeartsEngine
from hearts_gym.envs import HeartsGame, Card

from random_bot import RandomBot
from heuristic_bot import HeuristicBot
from shoot_the_moon import STMBot

class HeartsEnvironment(gym.Env):
    OBSERVATION_SIZE = 54

    def __init__(self, opponents = None):
        super().__init__()
        self.opponents = tuple(opponents)
        self.action_space = spaces.Discrete(52)
        self.observation_space = spaces.Box(low=0, high=9, shape=(54,), dtype=np.int32,)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.engine = HeartsEngine(seed=seed)
        self.observation = self.engine.reset()
        self.play_opponents()

        return self.encode(), {}

    def step(self, action):
        current_score = self.observation.scores[0]
        result = self.engine.step(action)
        self.observation = result.observation

        if not result.done:
            result = self.play_opponents()

        if self.observation is None:
            scores = result.final_scores
            reward = (current_score - scores[0]) / 26
            return (
                np.zeros(54, dtype=np.int32),
                reward,
                True,
                False,
                {"final_scores": scores},
            )
        post_score = self.observation.scores[0]
        reward = (current_score - post_score) / 26
        return self.encode(), reward, False, False, {}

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
        cards = np.zeros(52, dtype=np.int32)

        cards[list(observation.hand)] = 1

        for player, card in observation.table:
            cards[card] = 2 + player

        for player, collected_cards in enumerate(observation.collected):
            cards[list(collected_cards)] = 6 + player

        flags = np.array([
                observation.hearts_broken,
                observation.first_trick,],
            dtype=np.int32,
        )

        return np.concatenate([cards, flags])

# player_0 = HeuristicBot()
# env = HeartsEnvironment([RandomBot(), RandomBot(), RandomBot()])
# observation, info = env.reset()
# done = False

# while not done:
#     action = player_0.choose_action(env.observation)
#     observation, reward, terminated, truncated, info = env.step(action)
#     done = terminated or truncated

# print("final Scores:", info["final_scores"])
# print("reward:", reward)