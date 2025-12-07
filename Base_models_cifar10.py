import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import os  # For saving files

# CIFAR-10 mean and std for better normalization
cifar_mean = np.array([0.4914, 0.4822, 0.4465])
cifar_std = np.array([0.2023, 0.1994, 0.2010])

# Load CIFAR-10
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Normalize: Subtract mean, divide by std
x_train = (x_train.astype('float32') - cifar_mean) / cifar_std
x_test = (x_test.astype('float32') - cifar_mean) / cifar_std

# Flatten labels
y_train = y_train.flatten()
y_test = y_test.flatten()

num_classes = 10
print(f"Loaded CIFAR-10: {len(x_train)} train, {len(x_test)} test samples")

# Data Augmentation for training (better generalization)
train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)
train_datagen.fit(x_train)

# Model 1: Simple CNN (Enhanced for CIFAR-10 32x32)
def create_simple_cnn(input_shape=(32, 32, 3), num_classes=10):
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes)  # Logits
    ])
    return model

# Model 2: ResNetLite (Simplified for 32x32)
def residual_block(x, filters, kernel_size=3, stride=1, dropout_rate=0.25):
    shortcut = x
    # First conv
    x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    # Second conv
    x = layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)
    # Shortcut (if needed)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Add()([shortcut, x])
    x = layers.Activation('relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    return x

def create_resnet_lite(input_shape=(32, 32, 3), num_classes=10):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, strides=1, padding='same')(inputs)  # Adjusted for small input
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    # Residual blocks (2 for lightness on small images)
    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 64)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(num_classes)(x)  # Logits
    model = keras.Model(inputs, x)
    return model

# Model 3: MobileNetLite (Simplified for 32x32)
def depthwise_separable_block(x, filters, dropout_rate=0.25):
    # Depthwise conv
    x = layers.DepthwiseConv2D(3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    # Pointwise conv
    x = layers.Conv2D(filters, 1, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    return x

def create_mobilenet_lite(input_shape=(32, 32, 3), num_classes=10):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(16, 3, strides=1, padding='same')(inputs)  # Adjusted for small input
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    # Depthwise separable blocks (2 for lightness)
    x = depthwise_separable_block(x, 32)
    x = layers.DepthwiseConv2D(3, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = depthwise_separable_block(x, 64)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(num_classes)(x)  # Logits
    model = keras.Model(inputs, x)
    return model

# Instantiate and compile
model_names = ['SimpleCNN', 'ResNetLite', 'MobileNetLite']
models = [
    create_simple_cnn(),
    create_resnet_lite(),
    create_mobilenet_lite()
]

for model in models:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

print("Base models created and compiled.")

num_epochs = 10  # As requested

# Callbacks for improved training
callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
]

# Train each model with augmentation
for i, model in enumerate(models):
    print(f"\nTraining {model_names[i]}...")
    # Use generator for augmented training
    train_gen = train_datagen.flow(x_train, y_train, batch_size=128)
    val_split = int(0.9 * len(x_train))  # 10% val from train
    val_data = (x_train[val_split:], y_train[val_split:])
    
    history = model.fit(
        train_gen,
        steps_per_epoch=len(train_gen),
        epochs=num_epochs,
        validation_data=val_data,
        callbacks=callbacks,
        verbose=1
    )
    print(f"{model_names[i]} final train accuracy: {history.history['accuracy'][-1]:.4f}")

# Optional: Save trained models
for i, model in enumerate(models):
    model.save(f'{model_names[i]}_cifar10.h5')
print("Models saved (optional).")

def get_predictions(model, x_test):
    logits = model.predict(x_test, batch_size=128, verbose=0)
    probs = tf.nn.softmax(logits).numpy()
    return logits, probs

# Collect predictions
all_model_probs = []
test_labels = y_test

for i, model in enumerate(models):
    _, probs = get_predictions(model, x_test)
    all_model_probs.append(probs)
    # Quick individual accuracy
    preds = np.argmax(probs, axis=1)
    acc = accuracy_score(test_labels, preds)
    print(f"{model_names[i]} test accuracy: {acc:.4f}")

# Save predictions for weighting module (key outputs)
np.save('all_model_probs_cifar10.npy', all_model_probs)  # List of (10000, 10) arrays
np.save('test_labels_cifar10.npy', test_labels)
print(f"\nPredictions saved: {len(all_model_probs)} models, shape per model: {all_model_probs[0].shape}")
print("CIFAR-10 base models implementation complete! Proceed to weighted ensemble.")
