import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from hearts_gym_wrapper import HeartsEnvironment
from heuristic_bot import HeuristicBot
from shoot_the_moon import STMBot
from random_bot import RandomBot


# none of this works

class TransformerBlock(keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, seq_len=54):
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
        positions = inputs + self.pos(tf.range(tf.shape(inputs)[1]))
        one = positions + self.att(positions, positions)
        two = self.layernorm1(one)
        three = two + self.ffn(two)
        return self.layernorm2(three)

env = HeartsEnvironment([RandomBot(), RandomBot(), RandomBot()])
# model = keras.Sequential([
#     keras.layers.Input(shape=(54,), dtype=tf.int32),
#     keras.layers.Embedding(10, 6),
#     TransformerBlock(6, 4, 32),
#     keras.layers.Flatten(),
#     keras.layers.Dense(256, activation="relu"),
#     keras.layers.Dense(52),
# ])

model = keras.Sequential([
    keras.layers.Input(shape=(54,), dtype=tf.int32),
    keras.layers.Embedding(10, 16),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(52),
])

optimizer = keras.optimizers.Adam(learning_rate=0.0003)
recent_rewards = []

n_low_scores = []
score_arr = []

n_episodes = 3000
batch_size = 30
runs = n_episodes // batch_size
print_frequency = runs // 50
# save_frequency = runs // 5

for batch_num in range(runs):
    episode_log_probabilities = []
    rewards = []

    with tf.GradientTape() as tape:
        for _ in range(batch_size):
            observation, info = env.reset()
            log_probabilities = []
            done = False
            while not done:
                obs = np.asarray(observation, dtype=np.int32)
                logits = model(obs[None, :], training=True)[0]
                legal_mask = tf.convert_to_tensor(env.action_masks(), dtype=tf.bool)
                masked_logits = tf.where(legal_mask, logits, -1e9)
                action = int(tf.random.categorical(masked_logits[None, :], 1)[0, 0])
                log_probabilities.append(tf.nn.log_softmax(masked_logits)[action])
                observation, reward, done, scores, info = env.step(action)

            episode_log_probabilities.append(tf.reduce_sum(tf.stack(log_probabilities)))
            rewards.append(reward)

            scores = info["final_scores"]
            n_low_scores.append(int(min(scores) == scores[0]))
            score_arr.append(scores[0])
            recent_rewards.append(reward)

        r = np.asarray(rewards, dtype=np.float32)
        adv = (r - r.mean()) / (r.std() + 0.00001)
        loss = -tf.reduce_mean(tf.stack(episode_log_probabilities) * adv)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    if batch_num % print_frequency == 0:
        print(f"Batch {batch_num}:")
        print(f"average reward={np.mean(recent_rewards[-print_frequency * batch_size:])}")
        print(f"Lowest score %: {np.mean(n_low_scores[-print_frequency * batch_size:]) * 100}")
        print(f"Avg score: {np.mean(score_arr[-print_frequency * batch_size:])}")
        print("---")
    # if batch_num % save_frequency == 0:
    #     model.save(f"transformer_hearts_model_v2_{batch_num}.keras")

model.save("transformer_hearts_model_v0.keras")