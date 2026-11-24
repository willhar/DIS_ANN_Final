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
        one = inputs + self.att(inputs, inputs)
        two = self.layernorm1(one)
        three = inputs + self.ffn(two)
        return self.layernorm2(three)

env = HeartsEnvironment([STMBot(), RandomBot(), HeuristicBot()])
model = keras.Sequential([
    keras.layers.Input(shape=(54,), dtype=tf.int32),
    keras.layers.Embedding(54, 16),
    TransformerBlock(16, 4, 64),
    keras.layers.Flatten(),
    keras.layers.Dense(1028, activation="relu"),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(52),
])

optimizer = keras.optimizers.Adam(learning_rate=0.001)
recent_rewards = []

n_low_scores = []
score_arr = []

n_episodes = 5000

for episode in range(n_episodes):
    observation, info = env.reset()
    log_probabilities = []
    done = False
    with tf.GradientTape() as tape:
        while not done:
            obs = np.asarray(observation, dtype=np.int32)
            logits = model(obs[None, :], training=True)[0]
            legal_mask = tf.convert_to_tensor(env.action_masks(), dtype=tf.bool,)
            masked_logits = tf.where(legal_mask, logits, -1e9)
            action = int(tf.random.categorical(masked_logits[None, :], 1)[0, 0])
            log_probability = tf.nn.log_softmax(masked_logits)[action]
            log_probabilities.append(log_probability)
            observation, reward, done, scores, info = env.step(action)

        loss = -1.0* reward * tf.reduce_sum(tf.stack(log_probabilities))

    scores = info["final_scores"] 
    if(min(scores)==scores[0]):
        n_low_scores.append(1)
    else:
        n_low_scores.append(0)
    score_arr.append(scores[0])

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    recent_rewards.append(reward)

    print_freq = 50
    if(episode % (n_episodes // print_freq) == 0):
        print(f"Episode {episode + 1}: \naverage reward={np.mean(recent_rewards[-(n_episodes//print_freq):]):.3f}")
        print(f"Lowest score %: {sum(n_low_scores[-(n_episodes//print_freq):]) / (n_episodes// print_freq) * 100}")
        print(f"Avg score: {sum(score_arr[-(n_episodes//print_freq):]) / (n_episodes//print_freq)}")
        print("---")

print(f"Episode {episode + 1}: \naverage reward={np.mean(recent_rewards[-(n_episodes//print_freq):]):.3f}")
print(f"Lowest score %: {sum(n_low_scores[-(n_episodes//print_freq):]) / (n_episodes// print_freq) * 100}")
print(f"Avg score: {sum(score_arr[-(n_episodes//print_freq):]) / (n_episodes//print_freq)}")
print("---")

model.save("transformer_hearts_model_v1.keras")