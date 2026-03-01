import os
import json
import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
from sklearn.preprocessing import label_binarize
from tab_transformer_pytorch import TabTransformer
from torch.utils.data import DataLoader, TensorDataset
from itertools import cycle

matplotlib.use("Agg")

# Configuration
# Determine base directory (codeTrain) based on script location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Data is in ../dataset/test_processed.csv relative to codeTrain
TEST_DATA_PATH = os.path.join(BASE_DIR, "../dataset/test_processed.csv")
# Outputs is in codeTrain/Outputs
OUTPUT_DIR = os.path.join(BASE_DIR, "Outputs_1")

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
TEST_RESULTS_DIR = os.path.join(OUTPUT_DIR, "test_results")
IMAGES_DIR = os.path.join(TEST_RESULTS_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

# File paths
AGGREGATED_MODEL_PATH = os.path.join(MODEL_DIR, "aggregated_model.pt")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_server.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder_server.pkl")
CATEGORIES_PATH = os.path.join(MODEL_DIR, "categories.pkl")
NUM_CONTINUOUS_PATH = os.path.join(MODEL_DIR, "num_continuous.pkl")

def load_test_data(file_path):
    print(f"[TEST] Loading test data from {file_path}")
    # Read CSV (assuming headers exist as verified in terminal)
    df = pd.read_csv(file_path)
    
    # Normalize Label column
    if 'label' in df.columns and 'Label' not in df.columns:
        print("[TEST] Renaming 'label' to 'Label'")
        df.rename(columns={'label': 'Label'}, inplace=True)
        
    # Preprocessing: Clean infinite/NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # Preprocessing: Log transform large columns
    large_value_cols = ['Rate', 'Tot sum', 'Max', 'AVG', 'Std', 'Tot size', 'Variance']
    for col in large_value_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col].clip(lower=0))
            
    # Normalize Label values
    if 'Label' in df.columns:
        df['Label'] = df['Label'].astype(str).str.lower().str.strip()
        
        # Mapping Dictionary
        mapping = {
            'benigntraffic': 'benign',
            'dictionarybruteforce': 'brute force',
            'vulnerabilityscan': 'recon',
            'browserhijacking': 'web-based',
            'sqlinjection': 'web-based',
            'xss': 'web-based',
            'uploading_attack': 'web-based',
            'commandinjection': 'web-based'
        }
        
        def map_label(label):
            if label in mapping:
                return mapping[label]
            if label.startswith('ddos'):
                return 'ddos'
            if label.startswith('dos'):
                return 'dos'
            if label.startswith('mirai'):
                return 'mirai'
            if 'recon' in label:
                return 'recon'
            if 'bruteforce' in label:
                return 'brute force'
            if 'web' in label:
                return 'web-based'
            return label # fallback
            
        print("[TEST] Applying label mapping...")
        df['Label'] = df['Label'].apply(map_label)
        
    return df

def main():
    if not os.path.exists(TEST_DATA_PATH):
        print(f"[ERROR] Test data file not found: {TEST_DATA_PATH}")
        return

    # 1. Load Artefacts
    if not os.path.exists(SCALER_PATH) or not os.path.exists(ENCODER_PATH):
        print("[ERROR] Preprocessors (scaler/encoder) not found. Train the model first.")
        return

    print("[TEST] Loading preprocessors...")
    scaler = joblib.load(SCALER_PATH)
    le = joblib.load(ENCODER_PATH)
    categories_sizes = joblib.load(CATEGORIES_PATH)
    num_continuous = joblib.load(NUM_CONTINUOUS_PATH)
    
    print(f"[TEST] Loaded Encoder Classes: {len(le.classes_)}")
    
    # 2. Load and Preprocess Test Data
    df_test = load_test_data(TEST_DATA_PATH)
    print(f"[TEST] Loaded {len(df_test)} test samples.")

    print(f"[DEBUG] Model classes (Encoder): {le.classes_}")
    print(f"[DEBUG] Test data classes: {df_test['Label'].unique()}")

    # Drop unknown labels
    df_test = df_test[df_test['Label'].isin(le.classes_)]
    print(f"[TEST] Samples after filtering unknown labels: {len(df_test)}")
    
    # Encode Labels
    y_test = le.transform(df_test['Label'])
    
    # Split Features
    # Logic from data_processing.py: get all object cols except Label*
    categorical_cols = df_test.select_dtypes(include=['object']).columns.tolist()
    if "Label" in categorical_cols: categorical_cols.remove("Label")
    if "Label_Original" in categorical_cols: categorical_cols.remove("Label_Original")
    
    feature_cols = [c for c in df_test.columns if c not in ["Label", "Label_enc", "Label_Original"]]
    cont_cols = [c for c in feature_cols if c not in categorical_cols]
    
    # Verify columns match training expectation
    # Note: We rely on the order being preserved or matching logic. 
    # Ideally, we should check against a saved list of feature names, but assuming same schema for now.
    
    # Transform Features
    if cont_cols:
        X_test_cont = scaler.transform(df_test[cont_cols])
    else:
        X_test_cont = df_test[feature_cols].values # Fallback if no cat
    
    X_test_cat = df_test[categorical_cols].values.astype(int) if categorical_cols else np.zeros((len(df_test), 0))
    
    # Convert to Tensor
    X_test_cont = torch.tensor(X_test_cont, dtype=torch.float32)
    X_test_cat = torch.tensor(X_test_cat, dtype=torch.long)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # 3. Load Model
    print("[TEST] Loading model...")
    num_classes = len(le.classes_)
    hyperparams = {
        "categories": categories_sizes,
        "num_continuous": num_continuous,
        "dim": 256,
        "dim_out": num_classes,
        "depth": 8,
        "heads": 8,
        "attn_dropout": 0.4,
        "ff_dropout": 0.4,
        "mlp_hidden_mults": (4, 2),
        "mlp_act": torch.nn.ReLU(),
    }
    
    model = TabTransformer(**hyperparams)
    try:
        model.load_state_dict(torch.load(AGGREGATED_MODEL_PATH))
    except Exception as e:
        print(f"[ERROR] Failed to load model state: {e}")
        print("Attempting with map_location='cpu' for safety...")
        model.load_state_dict(torch.load(AGGREGATED_MODEL_PATH, map_location='cpu'))

    model.eval()

    # 4. Evaluation
    test_loader = DataLoader(
        TensorDataset(X_test_cat, X_test_cont, y_test_tensor),
        batch_size=1024, shuffle=False
    )
    
    print("[TEST] Running inference...")
    y_true, y_pred, y_scores = [], [], []
    
    with torch.no_grad():
        for cat_data, cont_data, labels in test_loader:
            out = model(cat_data, cont_data)
            pred = torch.argmax(out, dim=1)
            score = torch.softmax(out, dim=1)
            
            y_true.extend(labels.numpy())
            y_pred.extend(pred.numpy())
            y_scores.extend(score.numpy())
            
    # Metrics
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    try:
        auc = roc_auc_score(y_true, np.array(y_scores), multi_class='ovr', average='weighted')
    except:
        auc = 0.0
        
    print(f"\n[TEST RESULTS] Accuracy: {acc:.4f}")
    print(f"[TEST RESULTS] F1 Score: {f1:.4f}")
    print(f"[TEST RESULTS] ROC AUC: {auc:.4f}")
    
    # Save Report
    report = classification_report(y_true, y_pred, target_names=[str(c) for c in le.classes_])
    with open(os.path.join(TEST_RESULTS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
    print(f"[TEST] Report saved to {TEST_RESULTS_DIR}/classification_report.txt")
    
    # 5. Visualizations
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_sum = cm.sum(axis=1)[:, np.newaxis]
    cm_sum[cm_sum == 0] = 1
    cm_percent = cm.astype('float') / cm_sum
    
    plt.figure(figsize=(20, 16))
    annot_labels = np.where(cm_percent > 0.01, np.round(cm_percent, 2).astype(str), "")
    sns.heatmap(cm_percent, annot=annot_labels, fmt="", cmap="Blues", linewidths=0.1)
    
    plt.title("Confusion Matrix (Normalized) - Test Set")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "confusion_matrix_test.png"), dpi=150)
    plt.close()
    
    # ROC Curve
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    fpr, tpr, roc_auc_dict = {}, {}, {}
    y_scores_arr = np.array(y_scores)
    
    plt.figure(figsize=(10, 6))
    colors = cycle(["blue", "red", "green", "orange", "purple"])
    
    # Plot top 5 classes or all if small
    for i, color in zip(range(min(num_classes, 10)), colors):
        if i < y_true_bin.shape[1]:
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_scores_arr[:, i])
            roc_auc_dict[i] = roc_auc_score(y_true_bin[:, i], y_scores_arr[:, i])
            plt.plot(fpr[i], tpr[i], color=color, lw=1.5, label=f"Class {i} (AUC={roc_auc_dict[i]:.2f})")
            
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Test Set")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(IMAGES_DIR, "roc_curve_test.png"), dpi=150)
    plt.close()
    
    print(f"[TEST] Plots saved to {IMAGES_DIR}")

if __name__ == "__main__":
    main()
