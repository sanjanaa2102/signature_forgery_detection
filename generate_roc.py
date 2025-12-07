import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_curve, auc

# --- CONFIGURATION ---
# UPDATE THIS PATH to where your test images are!
TEST_DIR = 'data/raw/test'  
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def plot_roc(model_path, model_name):
    print(f"Loading {model_name} from {model_path}...")
    if not os.path.exists(model_path):
        print(f"ERROR: Could not find model at {model_path}")
        return

    model = tf.keras.models.load_model(model_path)

    # Prepare Data Generator
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False  # IMPORTANT: Don't shuffle for evaluation!
    )

    # Get Predictions (Probabilities, NOT 0/1)
    print("Running predictions...")
    y_pred_probs = model.predict(test_generator)
    y_true = test_generator.classes

    # Calculate ROC
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    
    save_path = f"{model_name}_fixed_roc.png"
    plt.savefig(save_path)
    print(f"Success! Saved graph to {save_path}")

# Run for your models
# Check your filenames in the 'models' folder!
plot_roc('models/mobilenet_model.keras', 'MobileNet')
plot_roc('models/resnet50_model.keras', 'ResNet50')