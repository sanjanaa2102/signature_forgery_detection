import matplotlib.pyplot as plt
import numpy as np

print("Loading saved training history...")

# Load the history data from the file we saved
history_data = np.load('training_history.npy', allow_pickle=True).item()

# Determine the number of epochs from the loaded data
epochs_range = range(len(history_data['accuracy']))

print("Generating plots...")

# --- Create the plots ---
plt.figure(figsize=(12, 5))

# Plot for accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs_range, history_data['accuracy'], label='Training Accuracy')
plt.plot(epochs_range, history_data['val_accuracy'], label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

# Plot for loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, history_data['loss'], label='Training Loss')
plt.plot(epochs_range, history_data['val_loss'], label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

# Show the final graphs in a new window
plt.show()

print("--- Plotting script finished. ---")