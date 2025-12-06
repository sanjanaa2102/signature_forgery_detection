import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Settings
IMG_HEIGHT, IMG_WIDTH = 224, 224
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def analyze_model(model_filename):
    path = os.path.join(MODELS_DIR, model_filename)
    
    if not os.path.exists(path):
        print(f"❌ Could not find {model_filename}")
        return None, None, None

    print(f"Analyzing {model_filename}...")
    
    # 1. Calculate File Size (MB)
    size_bytes = os.path.getsize(path)
    size_mb = size_bytes / (1024 * 1024)
    
    # 2. Load Model & Count Parameters
    model = load_model(path)
    params_count = model.count_params()
    params_million = params_count / 1_000_000
    
    # 3. Measure Inference Time (Speed)
    # Create a dummy image to test speed
    dummy_image = np.random.random((1, IMG_HEIGHT, IMG_WIDTH, 3)).astype(np.float32)
    
    # Warm up the model (first run is always slow)
    model.predict(dummy_image, verbose=0)
    
    # Measure average speed over 50 runs
    start_time = time.time()
    for _ in range(50):
        model.predict(dummy_image, verbose=0)
    end_time = time.time()
    
    # Calculate time per image in milliseconds
    avg_time_sec = (end_time - start_time) / 50
    avg_time_ms = avg_time_sec * 1000
    
    return size_mb, params_million, avg_time_ms

# --- MAIN EXECUTION ---
print("\n" + "="*50)
print(f"{'METRIC':<20} | {'MOBILENET':<15} | {'RESNET50':<15}")
print("="*50)

# Analyze MobileNet
mob_size, mob_params, mob_time = analyze_model('mobilenet_model.keras')

# Analyze ResNet50
res_size, res_params, res_time = analyze_model('resnet50_model.keras')

# Print the Table Data
if mob_size and res_size:
    print("-" * 50)
    print(f"{'Model Size':<20} | {mob_size:.2f} MB        | {res_size:.2f} MB")
    print(f"{'Parameters':<20} | {mob_params:.2f} M         | {res_params:.2f} M")
    print(f"{'Inference Time':<20} | {mob_time:.1f} ms        | {res_time:.1f} ms")
    print("-" * 50)
    print("\nNOTE: For 'Training Time', check your memory of how long it took.")
    print("(e.g., if MobileNet took 5 mins, ResNet usually takes 3x that).")
    print("="*50 + "\n")