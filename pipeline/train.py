"""Pipeline step 2 - train the paddy CNN (SageMaker TensorFlow training job, script mode).

REUSED from Noob Dev MP3: architecture (model_def.py), class weights (cell 16),
optimizer + callbacks (cells 47-49), augmentation settings (cell 13).
NEW: reads SageMaker channels, uses tf.data + Keras augmentation layers instead of the
deprecated ImageDataGenerator, and exports a TF-Serving SavedModel for the endpoint.

Outputs in SM_MODEL_DIR (becomes model.tar.gz):
  1/              TF-Serving SavedModel (input: raw 0-255 pixels)
  model.keras     same serving model, used by the evaluation step
  classes.json    class order - the contract between training and serving
"""

import argparse
import json
import os

import numpy as np
import tensorflow as tf

from model_def import CLASSES, IMG_SIZE, build_cnn, build_serving_model


def load_split(path: str, shuffle: bool, batch_size: int, seed: int) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        path, labels="inferred", label_mode="categorical", class_names=CLASSES,
        image_size=IMG_SIZE, batch_size=batch_size, shuffle=shuffle, seed=seed,
    )


def augmenter(seed: int) -> tf.keras.Sequential:
    # Mirrors the MP3 ImageDataGenerator settings (rotation 45 deg, zoom 0.2,
    # shift 0.1, brightness 0.8-1.2, both flips, reflect fill). Shear has no Keras layer.
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.RandomRotation(45 / 360, fill_mode="reflect", seed=seed),
        L.RandomZoom(0.2, fill_mode="reflect", seed=seed),
        L.RandomTranslation(0.1, 0.1, fill_mode="reflect", seed=seed),
        L.RandomBrightness(0.2, value_range=(0.0, 1.0), seed=seed),
        L.RandomFlip("horizontal_and_vertical", seed=seed),
    ], name="augment")


def class_weights_from(train_dir: str) -> dict:
    counts = np.array([len(os.listdir(os.path.join(train_dir, c))) for c in CLASSES], dtype=float)
    total = counts.sum()
    return {i: float(total / (len(CLASSES) * n)) for i, n in enumerate(counts) if n > 0}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    p.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data/train"))
    p.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION", "data/validation"))
    # SageMaker's TensorFlow estimator also passes --model_dir (an S3 path for TF checkpoints).
    # We save to SM_MODEL_DIR instead, so ignore that and any other extra arguments.
    args, unknown = p.parse_known_args()
    if unknown:
        print("Ignoring extra arguments from SageMaker:", unknown)

    tf.keras.utils.set_random_seed(args.seed)

    rescale = tf.keras.layers.Rescaling(1.0 / 255)
    aug = augmenter(args.seed)
    train_ds = (load_split(args.train, True, args.batch_size, args.seed)
                .map(lambda x, y: (aug(rescale(x), training=True), y),
                     num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))
    valid_ds = (load_split(args.validation, False, args.batch_size, args.seed)
                .map(lambda x, y: (rescale(x), y))
                .prefetch(tf.data.AUTOTUNE))

    weights = class_weights_from(args.train)
    print("class weights:", json.dumps({CLASSES[i]: round(w, 3) for i, w in weights.items()}))

    cnn = build_cnn()
    cnn.compile(optimizer=tf.keras.optimizers.Adam(args.learning_rate),
                loss="categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]
    history = cnn.fit(train_ds, validation_data=valid_ds, epochs=args.epochs,
                      class_weight=weights, callbacks=callbacks, verbose=2)

    # Printed in "name=value;" form so SageMaker metric_definitions can capture it.
    print(f"best_val_accuracy={max(history.history['val_accuracy']):.4f};")

    serving = build_serving_model(cnn)
    os.makedirs(args.model_dir, exist_ok=True)
    serving.export(os.path.join(args.model_dir, "1"))          # TF-Serving format
    serving.save(os.path.join(args.model_dir, "model.keras"))  # for the evaluation step
    with open(os.path.join(args.model_dir, "classes.json"), "w") as f:
        json.dump(CLASSES, f)


if __name__ == "__main__":
    main()
