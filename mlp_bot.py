import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from hearts_gym_wrapper import HeartsEnvironment
from heuristic_bot import HeuristicBot
from random_bot import RandomBot
from shoot_the_moon import STMBot

env = HeartsEnvironment([HeuristicBot(), RandomBot(), STMBot()])
#model = keras.Sequential([
#    keras.layers.Input(shape=(54,), dtype=tf.int32),
#    keras.layers.Embedding(input_dim=10, output_dim=8),
#    keras.layers.Flatten(),
#    keras.layers.Dense(128, activation="relu"),
#    keras.layers.Dense(128, activation="relu"),
#   keras.layers.Dense(52),
#])

model = keras.models.load_model("Simple_MLP.keras", compile=False)
optimizer = keras.optimizers.Adam(learning_rate=0.001)
recent_rewards = []

n_low_scores = []
score_arr = []

n_episodes = 10000

for episode in range(n_episodes):
    observation, info = env.reset()
    log_probabilities = []
    done = False
    with tf.GradientTape() as tape:
        while not done:
            logits = model(
                np.expand_dims(observation, axis=0),
                training=True,)[0]
            legal_mask = tf.convert_to_tensor(
                env.action_masks(), dtype=tf.bool,)
            masked_logits = tf.where(legal_mask, logits, -1e9)
            action = int(tf.random.categorical(masked_logits[None, :], 1)[0, 0])
            log_probability = tf.nn.log_softmax(masked_logits)[action]
            log_probabilities.append(log_probability)
            observation, reward, done, scores, info = env.step(action)

        loss = -reward * tf.reduce_sum(tf.stack(log_probabilities))

    scores = info["final_scores"]
    if(min(scores)==scores[0]):
        n_low_scores.append(1)
    else:
        n_low_scores.append(0)
    score_arr.append(scores[0])

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    recent_rewards.append(reward)
    if(episode % (n_episodes // 10) == 0):
        print(f"Episode {episode + 1}: \naverage reward={np.mean(recent_rewards[-(n_episodes//10):]):.3f}")
        print(f"Lowest score %: {sum(n_low_scores[-(n_episodes//10):]) / (n_episodes//10)}")
        print(f"Avg score: {sum(score_arr[-(n_episodes//10):]) / (n_episodes//10)}")
        print("---")

model.save("Simple_MLP2.keras")git 