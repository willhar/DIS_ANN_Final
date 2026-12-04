import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from hearts_gym_wrapper import HeartsEnvironment
from heuristic_bot import HeuristicBot
from random_bot import RandomBot
from shoot_the_moon import STMBot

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

env = HeartsEnvironment([TrainableBot(keras.models.load_model("models/hearts_mlp_v3_interrupted.keras")), TrainableBot(keras.models.load_model("models/hearts_mlp_v3_interrupted.keras")), TrainableBot(keras.models.load_model("models/hearts_mlp_v3_interrupted.keras"))])

#model = keras.Sequential([
#   keras.layers.Input(shape=(54,), dtype=tf.int32),
#   keras.layers.Embedding(input_dim=10, output_dim=8),
##    keras.layers.LSTM(128, return_sequences=True),
#   keras.layers.LSTM(128),
#   keras.layers.Dense(128),
#   keras.layers.Dense(52),
#])
model = keras.models.load_model("models/hearts_rnn_v2.keras")
#print(model.summary())
optimizer = keras.optimizers.Adam(learning_rate=0.0003)
recent_rewards = []

n_low_scores = []
score_arr = []

n_episodes = 100_000
batch_size = 128
runs = n_episodes // batch_size
print_frequency = runs // 50
save_frequency = runs // 3
# try:
for batch_num in range(runs):
    # print(batch_num)
    all_log_probabilities = []
    all_returns = []

    with tf.GradientTape() as tape:
        for _ in range(batch_size):
            observation, info = env.reset()
            play_log_probabilities = []
            play_rewards = []
            done = False
            while not done:
                obs = np.asarray(observation, dtype=np.int32)
                logits = model(obs[None, :], training=True)[0]
                legal_mask = tf.convert_to_tensor(env.action_masks(), dtype=tf.bool)
                masked_logits = tf.where(legal_mask, logits, -1e9)
                action = int(tf.random.categorical(masked_logits[None, :], 1)[0, 0])
                play_log_probabilities.append(tf.nn.log_softmax(masked_logits)[action])
                observation, reward, done, scores, info = env.step(action)
                play_rewards.append(reward)

            returns = []
            running_return = 0
            for play_reward in play_rewards[::-1]:
                running_return+=play_reward
                returns.append(running_return)
            all_log_probabilities.extend(play_log_probabilities)
            all_returns.extend((returns[::-1]))
            episode_reward = sum(play_rewards)
            scores = info["final_scores"]
            n_low_scores.append(int(min(scores) == scores[0]))
            score_arr.append(scores[0])
            recent_rewards.append(episode_reward)

        returns = np.asarray(all_returns, dtype=np.float32)
        advantages = ((returns - returns.mean())/ (returns.std() + 0.00001))
        loss = -tf.reduce_mean(tf.stack(all_log_probabilities) * advantages)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    if batch_num % print_frequency == 0:
        print(f"Batch {batch_num}:")
        print(f"average reward={np.mean(recent_rewards[-print_frequency * batch_size * 13:])}")
        print(f"Lowest score %: {np.mean(n_low_scores[-print_frequency * batch_size:]) * 100}")
        print(f"Avg score: {np.mean(score_arr[-print_frequency * batch_size:])}")
        print("---")
        if batch_num % save_frequency == 0:
            model.save(f"hearts_rnn_v3_{batch_num}.keras")
# finally:
#     model.save("hearts_rnn_v0_interrupted.keras")
model.save("models/hearts_rnn_v3.keras")