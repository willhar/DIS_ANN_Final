import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from hearts_gym_wrapper import HeartsEnvironment
from heuristic_bot import HeuristicBot
from random_bot import RandomBot
from shoot_the_moon import STMBot
from bot_playground import TrainableBot

env = HeartsEnvironment([TrainableBot(keras.models.load_model("models/hearts_mlp_v2_1m_4686.keras")), TrainableBot(keras.models.load_model("models/hearts_mlp_v2_1m_4686.keras")), TrainableBot(keras.models.load_model("models/hearts_mlp_v2_1m_4686.keras"))])
#model = keras.Sequential([
#    keras.layers.Input(shape=(54,), dtype=tf.int32),
#    keras.layers.Embedding(input_dim=10, output_dim=8),
#    keras.layers.Flatten(),
#    keras.layers.Dense(128, activation="relu"),
#    keras.layers.Dense(128, activation="relu"),
#    keras.layers.Dense(52),
#])
model = keras.models.load_model("models/hearts_mlp_v31042.keras")
optimizer = keras.optimizers.Adam(learning_rate=0.0003)
recent_rewards = []

n_low_scores = []
score_arr = []

n_episodes = 500_000
batch_size = 128
runs = (n_episodes + batch_size - 1) // batch_size
print_frequency = max(1, runs // 10)
save_frequency = max(1, runs // 3)

for batch_num in range(runs):
    all_log_probabilities = []
    all_returns = []

    with tf.GradientTape() as tape:
        for _ in range(min(batch_size, n_episodes - batch_num * batch_size)):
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
        print(f"average reward={np.mean(recent_rewards[-print_frequency * batch_size:])}")
        print(f"Lowest score %: {np.mean(n_low_scores[-print_frequency * batch_size:]) * 100}")
        print(f"Avg score: {np.mean(score_arr[-print_frequency * batch_size:])}")
        print("---")
    if batch_num % save_frequency == 0:
        model.save(f"hearts_mlp_v3{batch_num}.keras")

#model.save("hearts_mlp_v3.keras")