# src/train.py

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.applications import ResNet50, MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import resnet50, densenet, mobilenet_v2
from tensorflow.keras.preprocessing import image_dataset_from_directory
import pickle

# Import settings from your config file
import config

# src/train.py

def load_data():
    """Loads train and validation datasets from DATA_DIR."""
    print(f"Loading data from {config.DATA_DIR}...")
    
    train_ds = image_dataset_from_directory(
        config.DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE
    )

    val_ds = image_dataset_from_directory(
        config.DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE
    )

    # Get class names *before* prefetching
    class_names = train_ds.class_names
    print(f"Found class names: {class_names}")

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    
    # Return class_names as well
    return train_ds, val_ds, class_names

# src/train.py

def build_model():
    """Builds the selected model for transfer learning based on config.MODEL_NAME."""
    print(f"Building {config.MODEL_NAME} model...")

    inputs = Input(shape=(config.IMG_HEIGHT, config.IMG_WIDTH, 3))

    # --- 1. Select Model and Preprocessing ---
    if config.MODEL_NAME == 'resnet50':
        x = resnet50.preprocess_input(inputs)
        base_model = ResNet50(include_top=False, weights='imagenet', input_tensor=x)
        config.FINE_TUNE_AT = 143 # ResNet50

    elif config.MODEL_NAME == 'densenet121':
        x = densenet.preprocess_input(inputs)
        base_model = DenseNet121(include_top=False, weights='imagenet', input_tensor=x)
        config.FINE_TUNE_AT = 427 # DenseNet121

    # --- THIS IS THE NEW PART ---
    elif config.MODEL_NAME == 'mobilenet':
        x = mobilenet_v2.preprocess_input(inputs)
        base_model = MobileNetV2(include_top=False, weights='imagenet', input_tensor=x)
        config.FINE_TUNE_AT = 140 # MobileNetV2 (a good default)
    # -----------------------------

    else:
        raise ValueError(f"Unknown MODEL_NAME: {config.MODEL_NAME}")

    # --- 2. Freeze Base Model ---
    base_model.trainable = False

    # --- 3. Add Custom Top Layers ---
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(config.NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=predictions)

    print("Model built successfully.")
    return model, base_model

def save_history(history, filepath_npy):
    """Saves the training history to a .npy file and .xlsx file."""
    print(f"Saving training history to {filepath_npy}...")
    np.save(filepath_npy, history.history)
    
    # Save as .xlsx for easy viewing
    hist_df = pd.DataFrame(history.history)
    hist_df.to_excel(config.HISTORY_XLSX_PATH, index=False)
    print(f"History also saved to {config.HISTORY_XLSX_PATH}")


# src/train.py

def main():
    # --- 1. CHECK IF MODEL ALREADY EXISTS ---
    if os.path.exists(config.MODEL_PATH):
        print(f"--- Model file found at {config.MODEL_PATH} ---")
        print("Skipping training. To re-train, delete the .keras file.")
        
        # --- NEW: Check if val_ds is saved, if not, save it ---
        if not os.path.exists(config.VAL_DATA_PATH):
            print("Validation dataset not found. Loading and saving it...")
            _, val_ds, class_names = load_data()
            print(f"Saving validation dataset to {config.VAL_DATA_PATH}...")
            tf.data.Dataset.save(val_ds, config.VAL_DATA_PATH)
            
            class_names_path = os.path.join(config.MODEL_DIR, 'class_names.npy')
            print(f"Saving class names to {class_names_path}...")
            np.save(class_names_path, class_names)
        else:
            print(f"Validation dataset already exists at {config.VAL_DATA_PATH}")
        return
    
    # --- 2. LOAD DATA ---
    train_ds, val_ds, class_names = load_data() # <-- MODIFIED

    # --- NEW: Save the validation dataset and class names ---
    print(f"Saving validation dataset to {config.VAL_DATA_PATH}...")
    tf.data.Dataset.save(val_ds, config.VAL_DATA_PATH)
    
    class_names_path = os.path.join(config.MODEL_DIR, 'class_names.npy')
    print(f"Saving class names to {class_names_path}...")
    np.save(class_names_path, class_names)
    # ----------------------------------------------------

    # --- 3. BUILD MODEL ---
    model, base_model = build_model()
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', patience=5, factor=0.2, min_lr=1e-6)
    
    # --- 4. STAGE 1: FEATURE EXTRACTION ---
    print("\n--- STAGE 1: FEATURE EXTRACTION (Training new top layers) ---")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history_feature_extraction = model.fit(
        train_ds,
        epochs=config.EPOCHS_FEATURE_EXTRACTION,
        validation_data=val_ds,
        callbacks=[early_stopping, reduce_lr]
    )

    # --- 5. STAGE 2: FINE-TUNING ---
    print("\n--- STAGE 2: FINE-TUNING (Unfreezing top ResNet layers) ---")
    
    base_model.trainable = True
    
    for layer in base_model.layers[:config.FINE_TUNE_AT]:
        layer.trainable = False
        
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history_fine_tuning = model.fit(
        train_ds,
        epochs=config.EPOCHS_FINE_TUNING,
        initial_epoch=history_feature_extraction.epoch[-1],
        validation_data=val_ds,
        callbacks=[early_stopping, reduce_lr]
    )

    # --- 6. SAVE MODEL AND HISTORY ---
    print("Training complete. Saving model...")
    model.save(config.MODEL_PATH)
    
    save_history(history_fine_tuning, config.HISTORY_NPY_PATH)

    print(f"\n--- Successfully trained and saved {config.MODEL_NAME} ---")

if __name__ == '__main__':
    main()