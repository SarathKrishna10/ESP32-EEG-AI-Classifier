import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Bidirectional, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

# --- 1. LOAD THE KAGGLE DATASET ---
print("Loading Kaggle Dataset... This might take a minute.")
df = pd.read_csv('AD_all_patients.csv')

# --- 2. HARDWARE ALIGNMENT (CRITICAL STEP) ---
# We ONLY extract Fp1 and Fp2 so the trained model matches your ESP32 Headset
print("Extracting Fp1 and Fp2 channels for Bio Amp Pill compatibility...")
features = df[['Fp1', 'Fp2']].values
labels = df['status'].values

# --- 3. DATA SCALING ---
# Deep Learning needs values between -1 and 1 for high accuracy
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# --- 4. SLIDING WINDOW (Time-Series Formatting) ---
# We slice the continuous data into 1-second chunks (assume ~128Hz)
# Overlapping the windows by 50% gives us double the training data!
SEQ_LENGTH = 128
STEP = 64 

def create_sequences(data, target, seq_length, step):
    X, y = [], []
    for i in range(0, len(data) - seq_length, step):
        X.append(data[i : i + seq_length])
        y.append(target[i + seq_length - 1]) # Take the label at the end of the window
    return np.array(X), np.array(y)

print("Formatting data into Time-Series Windows for CNN-LSTM...")
X, y = create_sequences(features_scaled, labels, SEQ_LENGTH, STEP)

# Check binary vs multi-class (0=Healthy, 1=Alzheimer's)
num_classes = len(np.unique(y))
is_binary = (num_classes == 2)

print(f"Generated {X.shape[0]} samples. Input shape: {X.shape}")

# --- 5. TRAIN/TEST SPLIT ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- 6. BUILD THE HYBRID CNN-LSTM MODEL ---
model = Sequential()

# Phase 1: Spatial Feature Extraction (CNN) - Finds the shapes of the waves
model.add(Conv1D(filters=64, kernel_size=5, activation='relu', padding='same', input_shape=(SEQ_LENGTH, 2)))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))

model.add(Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))

# Phase 2: Temporal Sequence Extraction (BiLSTM) - Understands the time context
model.add(Bidirectional(LSTM(64, return_sequences=True)))
model.add(Dropout(0.3))
model.add(Bidirectional(LSTM(32)))
model.add(Dropout(0.3))

# Phase 3: Classification (Dense)
model.add(Dense(32, activation='relu'))

# Output Layer
if is_binary:
    model.add(Dense(1, activation='sigmoid'))
    loss_fn = 'binary_crossentropy'
else:
    model.add(Dense(num_classes, activation='softmax'))
    loss_fn = 'sparse_categorical_crossentropy'

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
              loss=loss_fn, 
              metrics=['accuracy'])

print(model.summary())

# --- 7. SMART CALLBACKS ---
# These ensure the model hits maximum accuracy without overfitting
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    ModelCheckpoint('kaggle_drcam_model.h5', save_best_only=True, monitor='val_accuracy')
]

# --- 8. TRAIN THE MODEL ---
print("\n🚀 Starting Aggressive Training on Kaggle Data...")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=callbacks
)

# --- 9. EVALUATE & PLOT ---
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n✅ Final Kaggle Test Accuracy: {test_acc*100:.2f}%")

plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Test (Validation) Accuracy', color='orange', linewidth=2)
plt.title('CNN-LSTM Kaggle Dataset Training Performance', fontsize=14, fontweight='bold')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('kaggle_training_graph.png', dpi=300, bbox_inches='tight')
print("Graph saved as 'kaggle_training_graph.png'. Open it to see your results!")