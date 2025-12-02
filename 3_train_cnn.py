import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten, Dense, Dropout, Input
from sklearn.metrics import classification_report, confusion_matrix

print("CNN Training - Finger Gestures")
print("="*50)

# Uploading Data
print("\nLoading dataset...")

X_train = []
y_train = []
X_test = []
y_test = []

# Train
for gesture in range(6):
    for i in range(100):  #100 photos per finger (0-99)
        img = cv2.imread(f'dataset/train/{gesture}/img_{i:04d}.jpg', cv2.IMREAD_GRAYSCALE)
        if img is not None:
            X_train.append(img)
            y_train.append(gesture)

# Test
for gesture in range(6):
    for i in range(100, 150):  #50 photos per finger (100-150)
        img = cv2.imread(f'dataset/test/{gesture}/img_{i:04d}.jpg', cv2.IMREAD_GRAYSCALE)
        if img is not None:
            X_test.append(img)
            y_test.append(gesture)

# Numpy arrays
X_train = np.array(X_train).reshape(-1, 64, 64, 1)
X_test = np.array(X_test).reshape(-1, 64, 64, 1)
y_train = np.array(y_train)
y_test = np.array(y_test)

# Normalization
X_train = X_train / 255.0
X_test = X_test / 255.0

print(f"Train: {X_train.shape}")
print(f"Test: {X_test.shape}")

# Model Creating


model = Sequential()

model.add(Input(shape=(64, 64, 1)))

model.add(Conv2D(32, (3, 3), activation='relu'))
model.add(MaxPool2D((2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPool2D((2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(6, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

model.summary()

# Model Training

history = model.fit(X_train, y_train,
                    validation_data=(X_test, y_test),
                    epochs=20,
                    batch_size=32,
                    verbose=1)

# Evaluating

test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

# Предсказания
predictions = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, predicted_classes))

# Graphics
print("\nCreating plots...")

# Training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Test')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Test')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png')
plt.show()

# Saving
print("\nSaving model...")

model.save('finger_model.h5')
print("Model saved: finger_model.h5")
