
import os
import json
import random

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# Actual column names returned by the UCI dataset
FEATURES = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]

TARGET = "Machine failure"


# --------------------------------------------------
# 2. DOWNLOAD DATASET
# --------------------------------------------------

print("\nDownloading AI4I dataset...")

dataset = fetch_ucirepo(id=601)

X = dataset.data.features[FEATURES].copy()
y = dataset.data.targets[TARGET].copy()

print("\nDataset downloaded successfully!")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)

# Save dataset locally
combined = X.copy()
combined[TARGET] = y

combined.to_csv(
    os.path.join(DATA_DIR, "maintainai_dataset.csv"),
    index=False
)


# --------------------------------------------------
# 3. DATA CLEANING
# --------------------------------------------------

X = X.astype("float32")
y = y.astype("int32")

# Check for missing values
print("\nMissing values:")
print(X.isnull().sum())

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Dataset contains missing values. Clean them before training.")

print("\nFailure distribution:")
print(y.value_counts())


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 5. FEATURE SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.joblib")
)


# --------------------------------------------------
# 6. CLASS IMBALANCE HANDLING
# --------------------------------------------------

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(label): float(weight)
    for label, weight in zip(classes, weights)
}

print("\nClass weights:", class_weights)


# --------------------------------------------------
# 7. BUILD ARTIFICIAL NEURAL NETWORK
# --------------------------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(len(FEATURES),)),

    tf.keras.layers.Dense(
        32,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(
        16,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])


# --------------------------------------------------
# 8. COMPILE MODEL
# --------------------------------------------------

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),

        tf.keras.metrics.AUC(name="roc_auc"),

        tf.keras.metrics.AUC(
            name="pr_auc",
            curve="PR"
        )
    ]
)

print("\nANN Architecture:")
model.summary()


# --------------------------------------------------
# 9. TRAIN MODEL
# --------------------------------------------------

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_pr_auc",

    mode="max",

    patience=7,

    restore_best_weights=True
)

print("\nStarting ANN training...")

history = model.fit(

    X_train_scaled,

    y_train,

    validation_split=0.20,

    epochs=50,

    batch_size=64,

    class_weight=class_weights,

    callbacks=[early_stopping],

    verbose=1
)


# --------------------------------------------------
# 10. MODEL EVALUATION
# --------------------------------------------------

print("\nEvaluating model...")

loss, accuracy, roc_auc, pr_auc = model.evaluate(
    X_test_scaled,
    y_test,
    verbose=0
)

probabilities = model.predict(
    X_test_scaled,
    verbose=0
).flatten()

predictions = (probabilities >= 0.5).astype(int)

print("\n========== MODEL RESULTS ==========")

print(f"Test Loss: {loss:.4f}")

print(f"Test Accuracy: {accuracy:.4f}")

print(
    f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}"
)

print(
    f"PR-AUC: {average_precision_score(y_test, probabilities):.4f}"
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# --------------------------------------------------
# 11. SAVE TRAINED MODEL
# --------------------------------------------------

model.save(
    os.path.join(MODEL_DIR, "maintainai_ann.keras")
)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.joblib")
)

with open(
    os.path.join(MODEL_DIR, "feature_names.json"),
    "w"
) as file:

    json.dump(
        FEATURES,
        file,
        indent=4
    )


# --------------------------------------------------
# 12. SAVE TRAINING HISTORY
# --------------------------------------------------

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(
    os.path.join(MODEL_DIR, "training_history.json"),
    "w"
) as file:

    json.dump(
        history_data,
        file,
        indent=4
    )


# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\n====================================")
print("MAINTAINAI ANN TRAINING COMPLETED!")
print("====================================")

print("\nSaved files:")

print("1. models/maintainai_ann.keras")
print("2. models/scaler.joblib")
print("3. models/feature_names.json")
print("4. models/training_history.json")
print("5. data/maintainai_dataset.csv")
