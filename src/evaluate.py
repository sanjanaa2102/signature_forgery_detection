# src/evaluate.py

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tensorflow.keras.preprocessing import image_dataset_from_directory

# Import settings from your config file
import config

# src/evaluate.py

def load_test_data():
    """Loads the saved validation dataset."""
    if not os.path.exists(config.VAL_DATA_PATH):
        print(f"--- Validation dataset not found at {config.VAL_DATA_PATH} ---")
        print("Please run 'python src/train.py' first to create it.")
        return None
        
    print(f"Loading test data from {config.VAL_DATA_PATH}...")
    test_ds = tf.data.Dataset.load(config.VAL_DATA_PATH)
    return test_ds

def plot_history():
    """Loads history from .xlsx file and plots accuracy/loss."""
    print(f"Plotting history from {config.HISTORY_XLSX_PATH}...")
    
    if not os.path.exists(config.HISTORY_XLSX_PATH):
        print(f"Warning: History file not found at {config.HISTORY_XLSX_PATH}")
        return

    hist_df = pd.read_excel(config.HISTORY_XLSX_PATH)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(hist_df['accuracy'], label='Training Accuracy')
    plt.plot(hist_df['val_accuracy'], label='Validation Accuracy')
    plt.title(f'{config.MODEL_NAME} - Accuracy')
    plt.legend()
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(hist_df['loss'], label='Training Loss')
    plt.plot(hist_df['val_loss'], label='Validation Loss')
    plt.title(f'{config.MODEL_NAME} - Loss')
    plt.legend()
    
    plt.savefig(config.PLOT_ACCURACY_PATH)
    print(f"Saved accuracy/loss plot to {config.PLOT_ACCURACY_PATH}")

# src/evaluate.py

def evaluate_model(model, test_ds):
    """Evaluates the model and saves all plots and reports."""
    
    print("Evaluating model...")
    y_true = np.concatenate([y for x, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # --- NEW: Load class names from saved file ---
    print("Loading class names...")
    class_names_path = os.path.join(config.MODEL_DIR, 'class_names.npy')
    if not os.path.exists(class_names_path):
        print(f"--- class_names.npy not found at {class_names_path} ---")
        print("Please run 'python src/train.py' first.")
        return
    class_names = np.load(class_names_path, allow_pickle=True)
    print(f"Loaded class names: {class_names}")
    # ---------------------------------------------
    
    # --- 1. Classification Report ---
    print("\nClassification Report:")
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    report_df = pd.DataFrame(report).transpose()
    report_df.to_excel(config.TEST_RESULTS_XLSX_PATH)
    print(f"Saved classification report to {config.TEST_RESULTS_XLSX_PATH}")

    # --- 2. Confusion Matrix ---
    print("Plotting confusion matrix...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'{config.MODEL_NAME} - Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(config.PLOT_CONFUSION_PATH)
    print(f"Saved confusion matrix to {config.PLOT_CONFUSION_PATH}")
    
    # --- 3. ROC Curve (for binary classification) ---
    if config.NUM_CLASSES == 2:
        print("Plotting ROC curve...")
        fpr, tpr, _ = roc_curve(y_true, y_pred_probs[:, 1])
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{config.MODEL_NAME} - Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        plt.savefig(config.PLOT_ROC_PATH)
        print(f"Saved ROC curve to {config.PLOT_ROC_PATH}")

def main():
    # --- 1. CHECK IF MODEL EXISTS ---
    if not os.path.exists(config.MODEL_PATH):
        print(f"--- Model file not found at {config.MODEL_PATH} ---")
        print("Please run 'python src/train.py' first to train the model.")
        return

    # --- 2. LOAD MODEL ---
    print(f"Loading trained model from {config.MODEL_PATH}...")
    model = keras.models.load_model(config.MODEL_PATH)
    
    # --- 3. LOAD TEST DATA ---
    test_ds = load_test_data()

    # --- 4. PLOT TRAINING HISTORY ---
    plot_history()
    
    # --- 5. EVALUATE AND PLOT RESULTS ---
    evaluate_model(model, test_ds)
    
    print(f"\n--- Evaluation complete for {config.MODEL_NAME} ---")
    print(f"All reports saved to {config.REPORT_DIR}")

if __name__ == '__main__':
    main()