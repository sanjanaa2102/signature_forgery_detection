import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import math

print("Starting evaluation...")

# --- 1. Configuration (MUST MATCH YOUR TRAINING SCRIPT) ---
IMG_SIZE = (224, 224) # <-- Adjust this!
BATCH_SIZE = 8
data_dir = './data'

# --- 2. Load Model and Test Data ---
model = tf.keras.models.load_model('signature_model.keras')

# We use the validation split as our "test set" for this example
# IMPORTANT: Set shuffle=False to keep predictions and labels aligned
test_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2) # <-- Adjust split if needed

test_generator = test_datagen.flow_from_directory(
    data_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# Get ground truth labels and class names
y_true = test_generator.classes
class_labels = list(test_generator.class_indices.keys())
print(f"Found classes: {class_labels}")

# --- 3. Get Predictions ---
print("Making predictions...")
# Get raw probabilities
Y_prob = model.predict(test_generator)
# Convert probabilities to binary classes (0 or 1)
y_pred = np.where(Y_prob > 0.5, 1, 0).flatten()


# --- 4. Generate Confusion Matrix ---
print("Generating Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels)
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('mobilenet_confusion_matrix.png')
print("Saved mobilenet_confusion_matrix.png")


# --- 5. Generate ROC Curve ---
print("Generating ROC Curve...")
fpr, tpr, thresholds = roc_curve(y_true, Y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.savefig('mobilenet_roc_curve.png')
print("Saved mobilenet_roc_curve.png")


# --- 6. Generate Annotated Grid ---
print("Generating Annotated Grid...")
# Get a batch of images and their true labels
images, labels = next(test_generator)
# Make predictions on this batch
batch_probs = model.predict(images)
batch_preds = np.where(batch_probs > 0.5, 1, 0).flatten()

plt.figure(figsize=(15, 15))
grid_size = min(25, len(images)) # Show a max of 25 images
grid_dim = math.ceil(math.sqrt(grid_size))

for i in range(grid_size):
    plt.subplot(grid_dim, grid_dim, i + 1)
    plt.imshow(images[i])
    plt.axis('off')
    
    true_label = class_labels[int(labels[i])]
    pred_label = class_labels[batch_preds[i]]
    
    color = "green" if true_label == pred_label else "red"
    plt.title(f"True: {true_label}\nPred: {pred_label}", color=color)

plt.tight_layout()
plt.savefig('mobilenet_annotated_grid.png')
print("Saved mobilenet_annotated_grid.png")


# --- 7. Generate Test Results Excel File ---
print("Generating Test Results Excel...")
# Get all filenames from the generator
filenames = test_generator.filenames

# Create a DataFrame
results_df = pd.DataFrame({
    'Filename': filenames,
    'TrueLabel': y_true,
    'PredictedLabel': y_pred,
    'Probability': Y_prob.flatten()
})
# Map numeric labels back to class names
results_df['TrueLabel'] = results_df['TrueLabel'].map(test_generator.class_indices)
results_df['PredictedLabel'] = results_df['PredictedLabel'].map(test_generator.class_indices)

results_df.to_excel('mobilenet_test_results.xlsx', index=False)
print("Saved mobilenet_test_results.xlsx")
print("\nEvaluation complete!")