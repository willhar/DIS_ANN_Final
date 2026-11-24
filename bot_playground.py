import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from hearts_gym_wrapper import HeartsEnvironment
from heuristic_bot import HeuristicBot
from shoot_the_moon import STMBot
from random_bot import RandomBot


class TransformerBlock(keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, seq_len=54, trainable=True, dtype=1):
        super().__init__()
        self.pos = keras.layers.Embedding(seq_len, embed_dim)
        self.att = keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim//num_heads)
        self.ffn = keras.Sequential([
            keras.layers.Dense(ff_dim, activation="relu"),
            keras.layers.Dense(embed_dim)
        ])
        self.layernorm1 = keras.layers.LayerNormalization()
        self.layernorm2 = keras.layers.LayerNormalization()

    def call(self, inputs):
        one = inputs + self.att(inputs, inputs)
        two = self.layernorm1(one)
        three = inputs + self.ffn(two)
        return self.layernorm2(three)
    
model = keras.models.load_model("models/transformer_hearts_model_v1.keras", {"TransformerBlock":TransformerBlock})
print(model.summary())

env = HeartsEnvironment([STMBot(), RandomBot(), HeuristicBot()])
n_episodes = 1000
self_scores = []
opp_scores = []

for episode in range(n_episodes):
    observation, info = env.reset()
    done = False
    while not done:
        obs = np.asarray(observation, dtype=np.int32)
        logits = model(obs[None, :], training=True)[0]
        legal_mask = tf.convert_to_tensor(env.action_masks(), dtype=tf.bool,)
        masked_logits = tf.where(legal_mask, logits, -1e9)
        action = int(tf.random.categorical(masked_logits[None, :], 1)[0, 0])
        observation, reward, done, scores, info = env.step(action)
    scores = info["final_scores"] 
    self_scores.append(scores[0])
    opp_scores.append(sum(scores[1:])/3)

print(sum(self_scores)/n_episodes)
print(sum(opp_scores)/n_episodes)
    
