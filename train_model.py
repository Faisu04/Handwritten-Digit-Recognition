import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import mnist
import numpy as np

# Load MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1,28,28,1)/255.0
x_test = x_test.reshape(-1,28,28,1)/255.0

# Data augmentation with validation split
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    validation_split=0.1   # validation split moved here
)

# Create training and validation generators
train_gen = datagen.flow(x_train, y_train, batch_size=128, subset='training')
val_gen = datagen.flow(x_train, y_train, batch_size=128, subset='validation')

# Build CNN model
model = models.Sequential([
    layers.Input(shape=(28,28,1)),  # use Input() instead of input_shape in first Conv2D
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Early stopping to prevent overfitting
es = callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

# Train model
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30,
    callbacks=[es]
)

# Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc*100:.2f}%")

# Save model
model.save('mnist_cnn_highacc.h5')
print("✅ Model saved as mnist_cnn_highacc.h5")
