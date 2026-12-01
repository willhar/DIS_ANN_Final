import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from hearts_gym_wrapper import HeartsEnvironment
from heuristic_bot import HeuristicBot
from shoot_the_moon import STMBot
from random_bot import RandomBot

class TrainableBot:
    def __init__(self, model):
        self.model = model

    def choose_action(self, observation):
        encoded = np.zeros(54, dtype=np.int32)
        encoded[list(observation.hand)] = 1
        own_player = observation.player
        for player, card_id in observation.table:
            encoded[card_id] = 2 + ((player - own_player) % 4)

        for player, cards in enumerate(observation.collected):
            encoded[list(cards)] = 6 + ((player - own_player) % 4)

        encoded[52] = observation.hearts_broken
        encoded[53] = observation.first_trick
        logits = self.model(encoded[None, :], training=False)[0]
        legal_mask = np.zeros(52, dtype=bool)
        legal_mask[list(observation.legal_actions)] = True
        masked_logits = tf.where(legal_mask, logits, -1e9)
        return int(tf.argmax(masked_logits))
    
model = keras.models.load_model("hearts_mlp_v3_interrupted.keras")#, {"TransformerBlock":TransformerBlock})
# print(model.summary())

env = HeartsEnvironment([TrainableBot(keras.models.load_model("hearts_mlp_v3_1040.keras")), TrainableBot(keras.models.load_model("hearts_mlp_v3_520.keras")), TrainableBot(keras.models.load_model("hearts_mlp_v2_3_520.keras"))])
n_episodes = 1000
score_arr = []

for episode in range(n_episodes):
    observation, info = env.reset()
    done = False
    while not done:
        obs = np.asarray(observation, dtype=np.int32)
        legal_mask = tf.convert_to_tensor(env.action_masks(), dtype=tf.bool,)
        logits = model(obs[None, :], training=False)[0]
        masked_logits = tf.where(legal_mask, logits, -1e9)
        action = int(tf.argmax(masked_logits))
        observation, reward, done, scores, info = env.step(action)
    scores = info["final_scores"] 
    score_arr.append(scores)

print(f"Player 1 avg score: {sum(s[0] for s in score_arr) / n_episodes}, Winrate = {sum(1 for x in score_arr if x[0] == min(x)) / n_episodes}")
print(f"Player 2 avg score: {sum(s[1] for s in score_arr) / n_episodes}, Winrate = {sum(1 for x in score_arr if x[1] == min(x)) / n_episodes}")
print(f"Player 3 avg score: {sum(s[2] for s in score_arr) / n_episodes}, Winrate = {sum(1 for x in score_arr if x[2] == min(x)) / n_episodes}")
print(f"Player 4 avg score: {sum(s[3] for s in score_arr) / n_episodes}, Winrate = {sum(1 for x in score_arr if x[3] == min(x)) / n_episodes}")