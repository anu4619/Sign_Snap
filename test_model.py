
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

model_path = os.path.join(
    "backend",
    "TSR.keras"
)

print("TensorFlow version:", tf.__version__)
print("Keras version:", tf.keras.__version__)

model = load_model(model_path)

print("\nModel loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
