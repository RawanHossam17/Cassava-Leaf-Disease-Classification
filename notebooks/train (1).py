"""Train the Cassava MobileNetV2 classifier using train/validation only.

Training uses a short frozen-backbone warm-up, followed by fine-tuning the
last MobileNetV2 layers. The staged schedule is an explicit adaptation for
stable transfer learning; the test partition is not read in this file.
"""

import os
import shutil

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from model import (
    BASE_DIR,
    BATCH_SIZE,
    IMAGE_DIR,
    SEED,
    add_processed_image_paths,
    build_model,
    compile_model,
    create_dataset,
    set_seed,
)


OUTPUT_DIR = os.environ.get("CASSAVA_OUTPUT_DIR", "/kaggle/working/cassava_run")
WARMUP_EPOCHS = 8
FINE_TUNE_MAX_EPOCHS = 1000
FINE_TUNE_LAST_LAYERS = 50
HEAD_LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-5


def _trainable_parameter_count(model):
    return sum(
        int(tf.keras.backend.count_params(weight))
        for weight in model.trainable_weights
    )


def _callbacks(checkpoint_path, patience, reduce_patience):
    return [
        keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            mode="max",
            factor=0.1,
            patience=reduce_patience,
            min_delta=1e-4,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            min_delta=1e-4,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]


def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Read train and validation only. The test CSV remains untouched until
    # final evaluation in src/evaluate.py.
    train_df = pd.read_csv(os.path.join(BASE_DIR, "train_split.csv"))
    val_df = pd.read_csv(os.path.join(BASE_DIR, "val_split.csv"))
    add_processed_image_paths(train_df, val_df, image_dir=IMAGE_DIR)

    if train_df.empty or val_df.empty:
        raise ValueError("Training and validation splits must both contain images.")
    if train_df["label"].nunique() != 5 or val_df["label"].nunique() != 5:
        raise ValueError("Expected all five cassava classes in train and validation.")

    train_ds = create_dataset(
        train_df, training=True, batch_size=BATCH_SIZE, use_augmentation=True
    )
    val_ds = create_dataset(
        val_df, training=False, batch_size=BATCH_SIZE, use_augmentation=False
    )

    warmup_path = os.path.join(OUTPUT_DIR, "warmup_best.keras")
    fine_tune_path = os.path.join(OUTPUT_DIR, "fine_tune_best.keras")
    best_model_path = os.path.join(OUTPUT_DIR, "best_cassava_mobilenetv2.keras")

    # Stage 1: let the new classifier head adapt while preserving ImageNet features.
    model = build_model()
    feature_extractor = model.layers[1]
    feature_extractor.trainable = False
    compile_model(model, learning_rate=HEAD_LEARNING_RATE)

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print("Stage 1: training classifier head with MobileNetV2 frozen")
    print(f"Trainable parameters: {_trainable_parameter_count(model)}")

    warmup_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=WARMUP_EPOCHS,
        callbacks=_callbacks(warmup_path, patience=3, reduce_patience=2),
        verbose=1,
    )

    # Restore the best head checkpoint before unfreezing the final backbone layers.
    model = keras.models.load_model(warmup_path)
    feature_extractor = model.layers[1]
    feature_extractor.trainable = True
    for layer in feature_extractor.layers[:-FINE_TUNE_LAST_LAYERS]:
        layer.trainable = False
    for layer in feature_extractor.layers[-FINE_TUNE_LAST_LAYERS:]:
        # Keep pretrained batch-normalization statistics stable for small batches.
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False

    compile_model(model, learning_rate=FINE_TUNE_LEARNING_RATE)
    print("Stage 2: fine-tuning the last MobileNetV2 layers")
    print(f"Fine-tuned feature extractor: {feature_extractor.name}")
    print(f"Trainable parameters: {_trainable_parameter_count(model)}")

    fine_tune_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_MAX_EPOCHS,
        callbacks=_callbacks(fine_tune_path, patience=10, reduce_patience=4),
        verbose=1,
    )

    warmup_best = max(warmup_history.history["val_accuracy"])
    fine_tune_best = max(fine_tune_history.history["val_accuracy"])
    selected_path = fine_tune_path if fine_tune_best >= warmup_best else warmup_path
    shutil.copy2(selected_path, best_model_path)

    warmup_frame = pd.DataFrame(warmup_history.history)
    warmup_frame.insert(0, "stage", "head_warmup")
    warmup_frame.insert(1, "stage_epoch", range(1, len(warmup_frame) + 1))
    fine_tune_frame = pd.DataFrame(fine_tune_history.history)
    fine_tune_frame.insert(0, "stage", "fine_tuning")
    fine_tune_frame.insert(1, "stage_epoch", range(1, len(fine_tune_frame) + 1))
    history_df = pd.concat([warmup_frame, fine_tune_frame], ignore_index=True)
    history_df.to_csv(os.path.join(OUTPUT_DIR, "training_history.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for frame, label in [(warmup_frame, "head warm-up"), (fine_tune_frame, "fine-tuning")]:
        axes[0].plot(frame["accuracy"].to_list(), label=f"{label} train")
        axes[0].plot(frame["val_accuracy"].to_list(), linestyle="--", label=f"{label} val")
        axes[1].plot(frame["loss"].to_list(), label=f"{label} train")
        axes[1].plot(frame["val_loss"].to_list(), linestyle="--", label=f"{label} val")
    axes[0].set(title="Accuracy", xlabel="Epoch within stage", ylabel="Accuracy")
    axes[1].set(title="Loss", xlabel="Epoch within stage", ylabel="Loss")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=160)
    plt.close(fig)

    print(f"Best warm-up validation accuracy: {warmup_best:.4f}")
    print(f"Best fine-tuning validation accuracy: {fine_tune_best:.4f}")
    best_accuracy = max(
        max(warmup_history.history["val_accuracy"]),
        max(fine_tune_history.history["val_accuracy"]),
    )
    print(f"Best validation accuracy across training: {best_accuracy:.4f}")
    print(f"Selected checkpoint: {best_model_path}")
    print(f"Training history and curves: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
