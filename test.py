from tensorflow import keras
model = keras.models.load_model("models/hearts_mlp_v2_1m_4686.keras")
print(model.summary())