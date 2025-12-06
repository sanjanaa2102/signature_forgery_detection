# src/config.py

import os

# --- 1. CHOOSE YOUR MODEL ---
# Switch this to 'mobilenet' or 'densenet121' later
MODEL_NAME = 'mobilenet'

# --- 2. SET YOUR PROJECT VARIABLES ---
# (Update these as needed)
NUM_CLASSES = 2  # e.g., 2 for 'genuine' and 'forged'
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS_FEATURE_EXTRACTION = 15 # Epochs for 1st stage
EPOCHS_FINE_TUNING = 20        # Epochs for 2nd stage (Total epochs = 35)
FINE_TUNE_AT = 143             # Which ResNet layer to unfreeze (143 is a good default)

# --- 3. DEFINE ALL YOUR FILE PATHS ---
# (These paths are based on your organized folder)

# Source Data
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')

# Model Paths
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
VAL_DATA_PATH = os.path.join(MODEL_DIR, f'{MODEL_NAME}_val_dataset')
MODEL_PATH = os.path.join(MODEL_DIR, f'{MODEL_NAME}_model.keras')
TFLITE_PATH = os.path.join(MODEL_DIR, f'{MODEL_NAME}_model.tflite')

# Report Paths
REPORT_DIR = os.path.join(os.path.dirname(__file__), '..', 'reports')
FIGURES_DIR = os.path.join(REPORT_DIR, 'figures')
TABLES_DIR = os.path.join(REPORT_DIR, 'tables')

# Ensure directories exist
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# History & Result Files
HISTORY_NPY_PATH = os.path.join(MODEL_DIR, f'{MODEL_NAME}_training_history.npy')
HISTORY_XLSX_PATH = os.path.join(TABLES_DIR, f'{MODEL_NAME}_training_history.xlsx')
TEST_RESULTS_XLSX_PATH = os.path.join(TABLES_DIR, f'{MODEL_NAME}_test_results.xlsx')

# Plot Filenames
PLOT_ACCURACY_PATH = os.path.join(FIGURES_DIR, f'{MODEL_NAME}_accuracy_loss_plot.png')
PLOT_CONFUSION_PATH = os.path.join(FIGURES_DIR, f'{MODEL_NAME}_confusion_matrix.png')
PLOT_ROC_PATH = os.path.join(FIGURES_DIR, f'{MODEL_NAME}_roc_curve.png')

print(f"--- Config Initialized for model: {MODEL_NAME} ---")
print(f"Model will be saved to: {MODEL_PATH}")
print(f"Data will be loaded from: {DATA_DIR}")
print(f"Reports will be saved in: {REPORT_DIR}")