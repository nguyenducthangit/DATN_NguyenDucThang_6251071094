import io
import os
# FIX TIMEOUT: Set GRPC options để tránh timeout khi evaluate lâu
os.environ['GRPC_ARG_KEEPALIVE_TIME_MS'] = '300000'  # 5 phút  
os.environ['GRPC_ARG_KEEPALIVE_TIMEOUT_MS'] = '60000'  # 1 phút
os.environ['GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA'] = '0'  # Unlimited pings

import time
import logging
import json
from typing import List, Tuple, Dict, Optional
from flwr.server.strategy import FedAvg
from sklearn.cluster import DBSCAN
import torch.nn.functional as F
import numpy as np
import pandas as pd
import torch

import joblib
import flwr as fl

# THÊM MỚI: Import FedProx (BỎ Focal Loss vì làm chậm)
from fedprox_strategy import FedProxStrategy

from flwr.server import ServerConfig
from flwr.common import (
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, roc_curve, classification_report
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter

from tab_transformer_pytorch import TabTransformer
from data_processing import load_and_process_data

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import label_binarize
from itertools import cycle

# Configuration
DATA_PATH = "../dataset/data_train.csv"
OUTPUT_DIR = "Outputs"
feature_config = None

print(f"[SERVER] Using dataset: {DATA_PATH}")
print(f"[SERVER] Output directory: {OUTPUT_DIR}")

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
IMAGES_SERVER_DIR = os.path.join(OUTPUT_DIR, "images", "server")
LOG_PATH = os.path.join(OUTPUT_DIR, "logs", "log_server.txt")
AGGREGATED_MODEL_PATH = os.path.join(MODEL_DIR, "aggregated_model.pt")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_server.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder_server.pkl")
CATEGORIES_PATH = os.path.join(MODEL_DIR, "categories.pkl")
NUM_CONTINUOUS_PATH = os.path.join(MODEL_DIR, "num_continuous.pkl")


plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 13
})

SIMILARITY_THRESHOLD = 0.7
LAMBDA_PERF = 0.4
LAMBDA_CONV = 0.6

BATCH_SIZE = 512  
EPOCHS = 50 
NUM_ROUNDS = 50

NUM_CLIENTS = 2

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    filemode="a",
)

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

class FLServerTabTransformer:
    def __init__(self):
        self.IMAGES_SERVER_DIR = IMAGES_SERVER_DIR
        self.MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
        os.makedirs(self.MODEL_DIR, exist_ok=True)

        self.clients = [f"client_{i}" for i in range(NUM_CLIENTS)]
        print("[SERVER] Initializing server.")
        logging.info("[SERVER] Initializing server.")
        ensure_dir(MODEL_DIR)
        ensure_dir(IMAGES_SERVER_DIR)

        X, y, categorical_cols, num_classes, le, _ = load_and_process_data(DATA_PATH, feature_config)
        print(f"[SERVER] Data: {len(X)} samples, {len(categorical_cols)} categorical cols, {num_classes} classes")
        logging.info(f"[SERVER] Data: {len(X)} samples, {len(categorical_cols)} categorical cols, {num_classes} classes")
        logging.info(f"[SERVER] Using {X.shape[1]} features total")

        # Filter out classes with too few samples (< 4) for stratified splitting
        from collections import Counter
        class_counts = Counter(y)
        min_samples_required = 4  # Minimum needed: 2 for train, 1 for val, 1 for test
        valid_classes = {cls for cls, count in class_counts.items() if count >= min_samples_required}
        
        if len(valid_classes) < len(class_counts):
            removed_classes = [cls for cls in class_counts.keys() if cls not in valid_classes]
            print(f"[SERVER] Warning: Removing {len(removed_classes)} classes with < {min_samples_required} samples: {removed_classes}")
            logging.info(f"[SERVER] Filtered classes: {removed_classes}")
            
            # Filter data to include only valid classes
            valid_indices = np.array([i for i, label in enumerate(y) if label in valid_classes])
            X = X.iloc[valid_indices].reset_index(drop=True)
            y = y[valid_indices]
            
            # Remap labels to be continuous (0, 1, 2, ..., n-1)
            unique_labels = sorted(valid_classes)
            label_mapping = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
            y = np.array([label_mapping[label] for label in y])
            
            # Update num_classes after filtering
            num_classes = len(valid_classes)
            
            print(f"[SERVER] After filtering: {len(X)} samples, {num_classes} classes (remapped to 0-{num_classes-1})")
            logging.info(f"[SERVER] After filtering: {len(X)} samples, {num_classes} classes, label_mapping: {label_mapping}")

        client_datasets = self.split_data_for_clients(X, y, NUM_CLIENTS)
        for i, df_client in enumerate(client_datasets):
            client_data_path = os.path.join(OUTPUT_DIR, f"client_{i}_data.csv")
            df_client.to_csv(client_data_path, index=False)
            print(f"[SERVER] Client {i} assigned {len(df_client)} samples")
            logging.info(f"[SERVER] Client {i} assigned {len(df_client)} samples")


        # Exclude Label_Original and Label columns from continuous features
        cont_cols = [c for c in X.columns if c not in categorical_cols and c not in ["Label", "Label_Original"]]
        self.scaler = RobustScaler()
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=1 / 3, stratify=y_temp, random_state=42
        )

        if cont_cols:
            X_train_cont = self.scaler.fit_transform(X_train[cont_cols])
            X_val_cont = self.scaler.transform(X_val[cont_cols])
            X_test_cont = self.scaler.transform(X_test[cont_cols])
        else:
            X_train_cont = X_train.values
            X_val_cont = X_val.values
            X_test_cont = X_test.values

        X_train_cat = X_train[categorical_cols].values.astype(int) if categorical_cols else np.zeros((len(X_train), 0))
        X_val_cat = X_val[categorical_cols].values.astype(int) if categorical_cols else np.zeros((len(X_val), 0))
        X_test_cat = X_test[categorical_cols].values.astype(int) if categorical_cols else np.zeros((len(X_test), 0))

        joblib.dump(self.scaler, SCALER_PATH)
        joblib.dump(le, ENCODER_PATH)
        joblib.dump([X[c].nunique() for c in categorical_cols], CATEGORIES_PATH)
        joblib.dump(len(cont_cols), NUM_CONTINUOUS_PATH)

        self.X_train_cont = torch.tensor(X_train_cont, dtype=torch.float32)
        self.X_val_cont = torch.tensor(X_val_cont, dtype=torch.float32)
        self.X_test_cont = torch.tensor(X_test_cont, dtype=torch.float32)
        self.X_train_cat = torch.tensor(X_train_cat, dtype=torch.long)
        self.X_val_cat = torch.tensor(X_val_cat, dtype=torch.long)
        self.X_test_cat = torch.tensor(X_test_cat, dtype=torch.long)
        self.y_train = torch.tensor(y_train, dtype=torch.long)
        self.y_val = torch.tensor(y_val, dtype=torch.long)
        self.y_test = torch.tensor(y_test, dtype=torch.long)

        train_dataset = TensorDataset(self.X_train_cat, self.X_train_cont, self.y_train)
        self.train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_dataset = TensorDataset(self.X_val_cat, self.X_val_cont, self.y_val)
        # OPTIMIZATION: Tăng batch size cho validation để evaluate nhanh hơn (tránh timeout)
        self.val_loader = DataLoader(val_dataset, batch_size=2048, shuffle=False)  # Tăng từ 512 → 2048

        self.num_classes = num_classes
        self.categorical_cols = categorical_cols

        self.val_loss_history: List[float] = []
        self.val_accuracy_history: List[float] = []
        self.f1_score_history: List[float] = []
        self.roc_auc_history: List[float] = []
        self.round_times: List[float] = []

        cont_dim = len(cont_cols)
        categories_sizes = [X[c].nunique() for c in categorical_cols]
        self.hyperparams = {
            "categories": categories_sizes,
            "num_continuous": cont_dim,
            "dim": 320,  # BOOST: Increased from 256 to 320 for better capacity (+2-3% acc)
            "dim_out": num_classes,
            "depth": 8,  # Increased from 6 for more capacity
            "heads": 8,
            "attn_dropout": 0.4,  # Increased from 0.3 for regularization
            "ff_dropout": 0.4,   # Increased from 0.3
            "mlp_hidden_mults": (4, 2),
            "mlp_act": torch.nn.ReLU(),
        }
        self.model = TabTransformer(**self.hyperparams)
        print(f"[SERVER] TabTransformer ready - {self.hyperparams}")
        logging.info(f"[SERVER] TabTransformer ready - {self.hyperparams}")

    def _plot_training_progress(self):
        rounds = range(1, len(self.val_loss_history) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].plot(rounds, [x * 100 for x in self.val_accuracy_history],
                    label="Val Accuracy (%)", marker="s", linewidth=1.8)
        axes[0].plot(rounds, [x * 100 for x in self.f1_score_history],
                    label="F1 Score (%)", marker="^", linewidth=1.8)
        axes[0].set_title("Validation Accuracy & F1", fontsize=13)
        axes[0].set_xlabel("Round")
        axes[0].set_ylabel("Score (%)")
        axes[0].set_ylim(0, 100)
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].legend()

        axes[1].plot(rounds, self.val_loss_history,
                    label="Val Loss", marker="o", linewidth=1.8, color="tab:blue")
        axes[1].set_title("Validation Loss", fontsize=13)
        axes[1].set_xlabel("Round")
        axes[1].set_ylabel("Loss")
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].legend()

        plt.suptitle("Server Training Progress", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        plt.savefig(os.path.join(self.IMAGES_SERVER_DIR, "training_progress.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()



    


    def _plot_confusion_matrix(self, y_true, y_pred, save_matrix=True):
        # 1. Tính toán ma trận và chuẩn hóa
        cm = confusion_matrix(y_true, y_pred)
        
        # Save confusion matrix as numpy array and CSV for analysis
        if save_matrix:
            cm_npy_path = os.path.join(self.IMAGES_SERVER_DIR, "confusion_matrix.npy")
            cm_csv_path = os.path.join(self.IMAGES_SERVER_DIR, "confusion_matrix.csv")
            np.save(cm_npy_path, cm)
            pd.DataFrame(cm).to_csv(cm_csv_path)
            logging.info(f"Saved confusion matrix to {cm_npy_path} and {cm_csv_path}")
        
        cm_sum = cm.sum(axis=1)[:, np.newaxis]
        cm_sum[cm_sum == 0] = 1  # Tránh chia cho 0
        cm_percent = cm.astype("float") / cm_sum

        # --- PHẦN XUẤT FILE TXT ---
        report = classification_report(y_true, y_pred, digits=4)
        txt_path = os.path.join(self.IMAGES_SERVER_DIR, "classification_report.txt")
        with open(txt_path, "w") as f:
            f.write("CLASSIFICATION REPORT (Normalized / Percentage)\n")
            f.write("="*50 + "\n")
            f.write(report)
            f.write("\n\nRAW CONFUSION MATRIX:\n")
            f.write(np.array2string(cm))

        # --- PHẦN VẼ MA TRẬN VỚI PERCENTAGE ---
        plt.figure(figsize=(20, 16))
        
        # Create annotations with %
        # Nếu giá trị < 1%, không hiện số để đỡ rối
        annot_mask = cm_percent > 0.01 
        annot_text = np.empty_like(cm_percent, dtype=object)
        for i in range(cm_percent.shape[0]):
            for j in range(cm_percent.shape[1]):
                if annot_mask[i, j]:
                    annot_text[i, j] = f"{cm_percent[i, j]:.1%}"
                else:
                    annot_text[i, j] = ""

        sns.heatmap(
            cm_percent, 
            annot=annot_text, 
            fmt="", 
            cmap="Blues",
            annot_kws={"size": 10},
            linewidths=0.5,
            linecolor='gray',
            cbar_kws={'label': 'Tỉ lệ dự đoán đúng (%)'}
        )

        plt.title("Confusion Matrix (Server Validation) - Values in %", fontsize=16)
        plt.ylabel("True Label", fontsize=14)
        plt.xlabel("Predicted Label", fontsize=14)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.IMAGES_SERVER_DIR, "confusion_matrix_normalized.png"),
                    dpi=200, bbox_inches="tight")
        plt.close()

        def _plot_roc_curve(self, y_true, y_scores):
            y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
            fpr, tpr, roc_auc = {}, {}, {}
            for i in range(self.num_classes):
                fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], np.array(y_scores)[:, i])
                try:
                    roc_auc[i] = roc_auc_score(y_true_bin[:, i], np.array(y_scores)[:, i])
                except ValueError:
                    roc_auc[i] = 0.0

            plt.figure(figsize=(10, 6))
            colors = cycle(["blue", "red", "green", "orange", "purple"])
            for i, color in zip(range(self.num_classes), colors):
                plt.plot(fpr[i], tpr[i], color=color, lw=1.8,
                        label=f"Class {i} (AUC={roc_auc[i]:.2f})")
            plt.plot([0, 1], [0, 1], "k--", lw=1.5)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve - Server Validation")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(os.path.join(self.IMAGES_SERVER_DIR, "roc_curve.png"),
                        dpi=150, bbox_inches="tight")
            plt.close()

    
    # -------------------------
    # DDoS detection helpers
    # -------------------------
    def detect_ddos_by_threshold(self, y_true, y_scores, threshold=0.6, attack_label_idx=1):
            """
            Simple threshold-based detector:
            - attack_label_idx: index of the class that represents DDoS (adjust per your encoder)
            - returns indices flagged as DDoS and a summary dict.
            """
            probs = np.array(y_scores)  # shape (N, num_classes)
            attack_probs = probs[:, attack_label_idx]
            flagged_idx = np.where(attack_probs >= threshold)[0]

            # summary
            total = len(attack_probs)
            flagged = len(flagged_idx)
            perc = 100.0 * flagged / total if total > 0 else 0.0
            summary = {"total": total, "flagged": flagged, "percent_flagged": perc, "threshold": threshold}
            return flagged_idx.tolist(), summary

    def detect_ddos_by_dbscan(self, feature_matrix, eps=0.5, min_samples=5):
            """
            Unsupervised detection on feature matrix (np.array shape (N, D)).
            Returns indices labeled as noise (-1 by DBSCAN) => candidate anomalies.
            """
            if feature_matrix is None or len(feature_matrix) == 0:
                return [], {"msg": "empty feature matrix"}

            db = DBSCAN(eps=eps, min_samples=min_samples).fit(feature_matrix)
            labels = db.labels_
            noise_idx = np.where(labels == -1)[0]
            summary = {"n_samples": len(feature_matrix), "n_noise": len(noise_idx), "eps": eps, "min_samples": min_samples}
            return noise_idx.tolist(), summary

    def extract_model_embeddings(self, model, cat_tensor, cont_tensor):
            """
            Run forward pass to extract an embedding vector for each sample.
            This assumes TabTransformer returns class logits — if your TabTransformer
            supports returning intermediate embedding, adapt accordingly.
            We'll use the penultimate layer logits or softmax inputs as simple embedding:
            """
            model.eval()
            embeddings = []
            with torch.no_grad():
                # try to get last hidden layer: if model exposes attribute, use it.
                # fallback: use logits (before softmax) as low-dim embedding
                out = model(cat_tensor, cont_tensor)  # shape (N, num_classes)
                embeddings = out.cpu().numpy()
            return np.array(embeddings)

    # ------------------------- 




    def split_data_for_clients(self, X_df: pd.DataFrame, y: np.ndarray, num_clients: int):
        y = np.asarray(y)
        labels = np.unique(y)
        idx_per_client = [[] for _ in range(num_clients)]

        for label in labels:
            idx_label = np.where(y == label)[0]
            np.random.shuffle(idx_label)
            splits = np.array_split(idx_label, num_clients)
            for i, part in enumerate(splits):
                idx_per_client[i].extend(part.tolist())

        client_dfs: List[pd.DataFrame] = []
        for i in range(num_clients):
            inds = np.array(idx_per_client[i], dtype=int)
            X_client = X_df.iloc[inds].copy()
            y_client = y[inds]
            df_client = X_client.copy()
            df_client["Label"] = y_client
            client_dfs.append(df_client)

            dist = dict(Counter(y_client))
            print(f"[SERVER] Client {i}: {len(df_client)} samples, label dist: {dist}")
            logging.info(f"[SERVER] Client {i}: {len(df_client)} samples, label dist: {dist}")

        total_rows = sum(len(df) for df in client_dfs)
        assert total_rows == len(X_df), "Tổng số mẫu sau chia phải bằng toàn bộ dữ liệu"
        return client_dfs


    def evaluate_val(self, model: torch.nn.Module) -> Dict[str, float]:
        model.eval()
        correct, total, total_loss = 0, 0, 0.0
        all_preds, all_labels, all_scores = [], [], []
        
        # Sử dụng CrossEntropy đơn giản (nhanh hơn Focal Loss)
        loss_fn = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for cat_data, cont_data, labels in self.val_loader:
                out = model(cat_data, cont_data)
                loss = loss_fn(out, labels)
                total_loss += loss.item() * labels.size(0)
                _, predicted = torch.max(out.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.numpy())
                all_labels.extend(labels.numpy())
                all_scores.extend(torch.softmax(out, dim=1).numpy())

        val_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        try:
            roc_auc = roc_auc_score(all_labels, np.array(all_scores), multi_class="ovr", average="weighted")
        except ValueError:
            roc_auc = 0.0
        return {"val_loss": val_loss, "val_accuracy": accuracy, "f1_score": f1, "roc_auc": roc_auc}

    def evaluate_test(self, model: torch.nn.Module) -> Dict[str, float]:
        model.eval()
        correct, total, total_loss = 0, 0, 0.0
        all_preds, all_labels, all_scores = [], [], []
        
        # Sử dụng CrossEntropy đơn giản (nhanh hơn Focal Loss)
        loss_fn = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for cat_data, cont_data, labels in DataLoader(
                TensorDataset(self.X_test_cat, self.X_test_cont, self.y_test),
                batch_size=1024, shuffle=False
            ):
                out = model(cat_data, cont_data)
                loss = loss_fn(out, labels)
                total_loss += loss.item() * labels.size(0)
                _, predicted = torch.max(out.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.numpy())
                all_labels.extend(labels.numpy())
                all_scores.extend(torch.softmax(out, dim=1).numpy())

        test_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        try:
            roc_auc = roc_auc_score(all_labels, np.array(all_scores), multi_class="ovr", average="weighted")
        except ValueError:
            roc_auc = 0.0
        return {"test_loss": test_loss, "test_accuracy": accuracy, "f1_score": f1, "roc_auc": roc_auc}


class FedMADE_GSA_Strategy(FedAvg):
    def __init__(self, server_obj, clients, eps=0.3, min_samples=3, lr=0.001, max_iter=100, gsa_thresh=0.7, evaluate_fn=None):
        super().__init__(evaluate_fn=evaluate_fn)
        self.server_obj = server_obj
        self.clients = clients

    def initialize_parameters(self, client_manager):
        """Provide initial global model parameters from server model."""
        initial_parameters = ndarrays_to_parameters([
            val.cpu().numpy() for val in self.server_obj.model.state_dict().values()
        ])
        return initial_parameters

    def aggregate_fit(self, server_round, results, failures):
        metrics = self.server_obj.evaluate_val(self.server_obj.model)
        self.server_obj.val_loss_history.append(metrics["val_loss"])
        self.server_obj.val_accuracy_history.append(metrics["val_accuracy"])
        self.server_obj.f1_score_history.append(metrics["f1_score"])
        self.server_obj.roc_auc_history.append(metrics["roc_auc"])
        ### code thêm phát hiện DDOS
        self.aggregate_detection(server_round, results)
        #####
        print(f"[SERVER] Round {server_round} - "
              f"Val Loss: {metrics['val_loss']:.4f}, "
              f"Val Acc: {metrics['val_accuracy']:.4f}, "
              f"F1: {metrics['f1_score']:.4f}, "
              f"ROC-AUC: {metrics['roc_auc']:.4f}")


        # -----------------------------
        # Server-side DDoS detection
        # -----------------------------
        # 1) Run on validation set: get scores and predictions
        _, _, val_scores = [], [], []
        # build scores using model on validation loader (reuse evaluate_val internal logic)
        # We'll get predictions and scores by repeating parts of evaluate_val to collect raw scores:
        all_scores = []
        all_labels = []
        with torch.no_grad():
            for cat_data, cont_data, labels in self.server_obj.val_loader:
                out = self.server_obj.model(cat_data, cont_data)
                all_scores.extend(torch.softmax(out, dim=1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # Threshold-based detection (assume attack_label_idx=1, tune threshold)
        flagged_idx, summary = self.server_obj.detect_ddos_by_threshold(all_labels, all_scores, threshold=0.7, attack_label_idx=1)
        print(f"[DETECTOR] Round {server_round} threshold detector summary: {summary}")
        logging.info(f"[DETECTOR] Round {server_round} threshold detector summary: {summary}")
        # Optionally, persist flagged samples or trigger alerts (write csv)
        if len(flagged_idx) > 0:
            # save a small report
            report_path = os.path.join(self.server_obj.IMAGES_SERVER_DIR, f"ddos_flags_round_{server_round}.txt")
            with open(report_path, "w") as fh:
                fh.write(str({"round": server_round, "threshold_summary": summary, "flagged_count": len(flagged_idx)}))
            print(f"[DETECTOR] Saved detection report to {report_path}")

        # Unsupervised DBSCAN on embeddings (optional)
        # build full tensors for val set
        # OPTIMIZATION: Sample 10% (max 10K) to prevent OOM
        import gc
        max_dbscan_samples = 10000
        total_val_samples = len(self.server_obj.X_val_cat)
        sample_size = min(max_dbscan_samples, int(total_val_samples * 0.1))
        
        if total_val_samples > sample_size:
            indices = np.random.choice(total_val_samples, sample_size, replace=False)
            cat_sampled = self.server_obj.X_val_cat[indices]
            cont_sampled = self.server_obj.X_val_cont[indices]
            print(f"[DETECTOR] Sampled {sample_size}/{total_val_samples} ({100*sample_size/total_val_samples:.1f}%) for DBSCAN")
        else:
            cat_sampled = self.server_obj.X_val_cat
            cont_sampled = self.server_obj.X_val_cont
        
        embeddings = self.server_obj.extract_model_embeddings(self.server_obj.model, cat_sampled, cont_sampled)
        noise_idx, dbsum = self.server_obj.detect_ddos_by_dbscan(embeddings, eps=0.6, min_samples=4)
        print(f"[DETECTOR] Round {server_round} DBSCAN summary: {dbsum}")
        logging.info(f"[DETECTOR] Round {server_round} DBSCAN summary: {dbsum}")
        if len(noise_idx) > 0:
            report_path = os.path.join(self.server_obj.IMAGES_SERVER_DIR, f"ddos_dbscan_round_{server_round}.txt")
            with open(report_path, "w") as fh:
                fh.write(str({"round": server_round, "dbscan_summary": dbsum, "noise_count": len(noise_idx)}))
            print(f"[DETECTOR] Saved DBSCAN report to {report_path}")
        
        # Free memory
        del embeddings, cat_sampled, cont_sampled, all_scores, all_labels
        gc.collect()

        #------------------

        return super().aggregate_fit(server_round, results, failures)
    
    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}
    


    def aggregate_detection(self, server_round, results):
        detection_reports = []

        for client, fit_res in results:
            metrics = fit_res.metrics
            if "local_detection" in metrics:
                try:
                    summary = json.loads(metrics["local_detection"])
                    detection_reports.append((client, summary))
                    print(f"[SERVER] Round {server_round} - Client {client} detection: {summary}")
                    logging.info(f"[SERVER] Round {server_round} - Client {client} detection: {summary}")
                except Exception as e:
                    print(f"[SERVER] Lỗi đọc detection từ client {client}: {e}")

        if detection_reports:
            total_flagged = sum(s["threshold_flagged"] for _, s in detection_reports)
            total_noise = sum(s["dbscan_noise"] for _, s in detection_reports)
            print(f"[SERVER] Tổng hợp detection Round {server_round}: "
                f"{total_flagged} flagged, {total_noise} noise")
            logging.info(f"[SERVER] Aggregated detection Round {server_round}: "
                        f"{total_flagged} flagged, {total_noise} noise")

        return detection_reports


def main():
    server = FLServerTabTransformer()

    def get_eval_fn(server: FLServerTabTransformer):
        def evaluate(server_round, parameters, config):
            params_dict = zip(server.model.state_dict().keys(), parameters)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            server.model.load_state_dict(state_dict, strict=True)
            metrics = server.evaluate_val(server.model)
            return metrics["val_loss"], metrics
        return evaluate

    strategy = FedMADE_GSA_Strategy(
        server_obj=server,
        clients=server.clients,
        evaluate_fn=get_eval_fn(server),
        eps=0.3, min_samples=3, lr=0.001, max_iter=100, gsa_thresh=0.7
    )

    print("[SERVER] Starting Flower server at 127.0.0.1:8080")
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    print("\n[SERVER] ===== FINAL TEST EVALUATION =====")
    test_metrics = server.evaluate_test(server.model)
    print(f"Test Loss={test_metrics['test_loss']:.4f}, "
          f"Test Acc={test_metrics['test_accuracy']:.4f}, "
          f"F1={test_metrics['f1_score']:.4f}, "
          f"ROC-AUC={test_metrics['roc_auc']:.4f}")
    torch.save(server.model.state_dict(), os.path.join(server.MODEL_DIR, "aggregated_model.pt"))
    print(f"[SERVER] Final model saved to {os.path.join(server.MODEL_DIR, 'aggregated_model.pt')}")

    server._plot_training_progress()
    
    test_loader = DataLoader(TensorDataset(server.X_test_cat, server.X_test_cont, server.y_test),
                            batch_size=1024, shuffle=False)
    y_true, y_pred, y_scores = [], [], []
    with torch.no_grad():
        for cat_data, cont_data, labels in test_loader:
            out = server.model(cat_data, cont_data)
            pred = torch.argmax(out, dim=1)
            score = torch.softmax(out, dim=1)
            y_true.extend(labels.numpy())
            y_pred.extend(pred.numpy())
            y_scores.extend(score.numpy())

    server._plot_confusion_matrix(y_true, y_pred)
    server._plot_roc_curve(y_true, y_scores)

# Code bo sung
class CustomFedProxStrategy(FedProxStrategy):
    """
    Custom FedProx Strategy that integrates:
    1. Server-side evaluation per round
    2. DDoS detection logic
    3. Metric logging/plotting
    """
    def __init__(self, server_obj, **kwargs):
        super().__init__(**kwargs)
        self.server_obj = server_obj

    def aggregate_fit(self, server_round, results, failures):
        # 1. Standard Aggregation
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        # 2. Evaluate global model on server validation set
        if aggregated_parameters is not None:
            # Update model with aggregated parameters
            params_dict = zip(self.server_obj.model.state_dict().keys(), parameters_to_ndarrays(aggregated_parameters))
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            self.server_obj.model.load_state_dict(state_dict, strict=True)
            
            # Evaluate
            metrics = self.server_obj.evaluate_val(self.server_obj.model)
            
            # 3. Log History
            self.server_obj.val_loss_history.append(metrics["val_loss"])
            self.server_obj.val_accuracy_history.append(metrics["val_accuracy"])
            self.server_obj.f1_score_history.append(metrics["f1_score"])
            self.server_obj.roc_auc_history.append(metrics["roc_auc"])
            
            print(f"[SERVER] Round {server_round} - "
                  f"Val Loss: {metrics['val_loss']:.4f}, "
                  f"Val Acc: {metrics['val_accuracy']:.4f}, "
                  f"F1: {metrics['f1_score']:.4f}, "
                  f"ROC-AUC: {metrics['roc_auc']:.4f}")
            logging.info(f"[SERVER] Round {server_round} - Val Loss: {metrics['val_loss']:.4f}, Val Acc: {metrics['val_accuracy']:.4f}")

        # 4. Integrate DDoS Detection
        self.aggregate_detection(server_round, results)
        
        return aggregated_parameters, aggregated_metrics

    def aggregate_detection(self, server_round, results):
        detection_reports = []
        for client, fit_res in results:
            metrics = fit_res.metrics
            if "local_detection" in metrics:
                try:
                    summary = json.loads(metrics["local_detection"])
                    detection_reports.append((client, summary))
                    print(f"[SERVER] Round {server_round} - Client {client} detection: {summary}")
                    logging.info(f"[SERVER] Round {server_round} - Client {client} detection: {summary}")
                except Exception as e:
                    print(f"[SERVER] Lỗi đọc detection từ client {client}: {e}")

        if detection_reports:
            total_flagged = sum(s["threshold_flagged"] for _, s in detection_reports)
            total_noise = sum(s["dbscan_noise"] for _, s in detection_reports)
            print(f"[SERVER] Tổng hợp detection Round {server_round}: {total_flagged} flagged, {total_noise} noise")


def main1():
    server = FLServerTabTransformer()

    def get_eval_fn(server: FLServerTabTransformer):
        def evaluate(server_round, parameters, config):
            params_dict = zip(server.model.state_dict().keys(), parameters)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            server.model.load_state_dict(state_dict, strict=True)
            metrics = server.evaluate_val(server.model)
            return metrics["val_loss"], metrics
        return evaluate

    # Sử dụng CustomFedProxStrategy để track history và custom logic
    strategy = CustomFedProxStrategy(
        server_obj=server,
        proximal_mu=0.01,
        evaluate_fn=get_eval_fn(server),
        min_fit_clients=2,
        min_available_clients=2,
    )

    print(f"[SERVER] Using Custom FedProx Strategy with μ=0.01 (Includes History Tracking)")
    logging.info("[SERVER] Strategy: CustomFedProxStrategy (FedProx + History Tracking + DDoS Detection)")

    print("[SERVER] Starting Flower server at 127.0.0.1:8080")
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS), # Demo 10 rounds
        strategy=strategy,
    )

    # --- Final test evaluation ---
    print("\n[SERVER] ===== FINAL TEST EVALUATION =====")
    test_metrics = server.evaluate_test(server.model)
    print(f"Test Loss={test_metrics['test_loss']:.4f}, "
          f"Test Acc={test_metrics['test_accuracy']:.4f}, "
          f"F1={test_metrics['f1_score']:.4f}, "
          f"ROC-AUC={test_metrics['roc_auc']:.4f}")

    torch.save(server.model.state_dict(), os.path.join(server.MODEL_DIR, "aggregated_model.pt"))
    print(f"[SERVER] Final model saved to {os.path.join(server.MODEL_DIR, 'aggregated_model.pt')}")

    # Vẽ biểu đồ line training progress (lúc này list đã có dữ liệu từ CustomFedProxStrategy)
    server._plot_training_progress()
    
    # Confusion Matrix
    test_loader = DataLoader(
        TensorDataset(server.X_test_cat, server.X_test_cont, server.y_test),
        batch_size=1024, shuffle=False
    )
    y_true, y_pred, y_scores = [], [], []
    with torch.no_grad():
        for cat_data, cont_data, labels in test_loader:
            out = server.model(cat_data, cont_data)
            pred = torch.argmax(out, dim=1)
            score = torch.softmax(out, dim=1)
            y_true.extend(labels.numpy())
            y_pred.extend(pred.numpy())
            y_scores.extend(score.numpy())

    server._plot_confusion_matrix(y_true, y_pred)
    server._plot_roc_curve(y_true, y_scores)


    # --- After final test predictions, run DDoS detectors ---
    try:
        le = joblib.load(ENCODER_PATH)
        print(f"[SERVER] Label encoder classes: {le.classes_}")
    except Exception:
        le = None

    # Tìm index của class DDoS trong encoder
    attack_label_idx = None
    if le is not None:
        for i, cls in enumerate(le.classes_):
            if "ddos" in str(cls).lower() or "dos" in str(cls).lower():
                attack_label_idx = i
                break
    if attack_label_idx is None:
        attack_label_idx = 1  # fallback nếu không tìm thấy

    # Threshold-based detection
    flagged_idx, thr_summary = server.detect_ddos_by_threshold(
        y_true, y_scores, threshold=0.7, attack_label_idx=attack_label_idx
    )
    print(f"[FINAL DETECTOR] Threshold summary: {thr_summary}")
    logging.info(f"[FINAL DETECTOR] Threshold summary: {thr_summary}")

    # DBSCAN anomaly detection
    test_embeddings = server.extract_model_embeddings(server.model, server.X_test_cat, server.X_test_cont)
    noise_idx, dbsum = server.detect_ddos_by_dbscan(test_embeddings, eps=0.6, min_samples=4)
    print(f"[FINAL DETECTOR] DBSCAN summary: {dbsum}")
    logging.info(f"[FINAL DETECTOR] DBSCAN summary: {dbsum}")

    # Lưu các mẫu bị flag
    if len(flagged_idx) > 0:
        flagged_df = pd.DataFrame({
            "true_label": np.array(y_true)[flagged_idx].tolist(),
            "pred_label": np.array(y_pred)[flagged_idx].tolist(),
            "score_ddos": np.array(y_scores)[:, attack_label_idx][flagged_idx].tolist()
        })
        out_path = os.path.join(OUTPUT_DIR, "ddos_flagged_final.csv")
        flagged_df.to_csv(out_path, index=False)
        print(f"[FINAL DETECTOR] Saved flagged examples to {out_path}")



if __name__ == "__main__":
    main1()
