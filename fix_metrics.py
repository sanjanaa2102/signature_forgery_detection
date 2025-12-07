def calculate_metrics(model_name):
    print(f"\n--- {model_name} MATRIX INPUT ---")
    print("Look at your Confusion Matrix plot.")
    # Asking for the raw numbers from the boxes
    # Assuming standard layout: 
    # Row 0: Genuine (Negative), Row 1: Forged (Positive)
    # But let's be explicit based on your classes.
    
    print("Enter the number of GENUINE signatures correctly predicted as GENUINE (True Negatives):")
    tn = int(input("TN: "))
    
    print("Enter the number of GENUINE signatures WRONGLY predicted as FORGED (False Positives):")
    fp = int(input("FP: "))
    
    print("Enter the number of FORGED signatures WRONGLY predicted as GENUINE (False Negatives):")
    fn = int(input("FN: "))
    
    print("Enter the number of FORGED signatures correctly predicted as FORGED (True Positives):")
    tp = int(input("TP: "))

    # Calculation Formulas
    # Class: Forged (Positive)
    prec_forged = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec_forged = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_forged = 2 * (prec_forged * rec_forged) / (prec_forged + rec_forged) if (prec_forged + rec_forged) > 0 else 0
    support_forged = tp + fn

    # Class: Genuine (Negative)
    prec_genuine = tn / (tn + fn) if (tn + fn) > 0 else 0
    rec_genuine = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_genuine = 2 * (prec_genuine * rec_genuine) / (prec_genuine + rec_genuine) if (prec_genuine + rec_genuine) > 0 else 0
    support_genuine = tn + fp

    print(f"\n\n=== CORRECT TABLE FOR {model_name} (Copy These Exact Values) ===")
    print(f"{'Class':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<10}")
    print("-" * 60)
    print(f"{'forged':<10} | {prec_forged:.6f}   | {rec_forged:.6f}   | {f1_forged:.6f}   | {support_forged}")
    print(f"{'genuine':<10} | {prec_genuine:.6f}   | {rec_genuine:.6f}   | {f1_genuine:.6f}   | {support_genuine}")
    print("-" * 60)

# Run for both
calculate_metrics("MODEL A (MobileNet)")
calculate_metrics("MODEL B (ResNet)")