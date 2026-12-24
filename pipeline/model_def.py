"""CNN architecture for paddy leaf disease classification.

REUSED from Noob Dev MP3 (src/Notebook/paddy-disease-classific.ipynb, cells 19-47).
Only change: the layers are wrapped in a function so the training script, the
local gate test and the notebook build exactly the same network.
"""

import tensorflow as tf

CLASSES = [
    "bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight",
    "blast", "brown_spot", "dead_heart", "downy_mildew", "hispa", "normal", "tungro",
]
IMG_SIZE = (224, 224)


def build_cnn(num_classes: int = len(CLASSES)) -> tf.keras.Model:
    """Six conv blocks -> GlobalAveragePooling -> Dense(128) -> Dropout -> softmax.

    Input: float images already scaled to [0, 1].
    """
    layers = tf.keras.layers
    model = tf.keras.Sequential(name="paddy_cnn")
    model.add(layers.Input(shape=(*IMG_SIZE, 3)))
    for filters in (32, 64, 128, 128, 128, 256):
        model.add(layers.Conv2D(filters, 3, activation="relu", padding="same"))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPool2D(pool_size=2, strides=2))
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model


def build_serving_model(cnn: tf.keras.Model) -> tf.keras.Model:
    """NEW for this assessment: put the 1/255 rescale inside the model.

    The endpoint then accepts raw 0-255 pixel values, so the caller cannot get
    the preprocessing wrong (one of the MP3 "contract" risks).
    """
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    outputs = cnn(x)
    return tf.keras.Model(inputs, outputs, name="paddy_cnn_serving")
