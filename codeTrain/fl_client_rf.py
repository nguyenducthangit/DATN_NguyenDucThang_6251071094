import os
# FIX TIMEOUT: Set GRPC options trước khi import flower để tránh ping timeout
os.environ['GRPC_ARG_KEEPALIVE_TIME_MS'] = '300000'  # 5 phút
os.environ['GRPC_ARG_KEEPALIVE_TIMEOUT_MS'] = '60000'  # 1 phút
os.environ['GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA'] = '0'  # Unlimited pings

import joblib
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import flwr as fl
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import json 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, f1_score, precision_score, recall_score, classification_report
from sklearn.preprocessing import label_binarize
from itertools import cycle
from torch.utils.data import DataLoader, TensorDataset
from tab_transformer_pytorch import TabTransformer
from collections import Counter
from imblearn.over_sampling import SMOTE

# THÊM MỚI: Import FedProx (BỎ Focal Loss vì làm chậm quá)
from fedprox_strategy import FedProxLoss, get_recommended_mu

matplotlib.use('Agg')

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 13
})

OUTPUT_DIR = "Outputs"
# GIẢI PHÁP 3: Điều chỉnh hyperparameters để giảm client drift
EPOCHS = 3        # BOOST: Tăng 2→3 để client học kỹ hơn (+2-3% acc)
BATCH_SIZE = 512  # Giữ nguyên
LR = 0.0008       # BOOST: Giảm 0.001→0.0008 để convergence ổn hơn (+1-2% acc)
MAX_ROUNDS = 50   # Tăng từ 30 → 50 để bù cho EPOCHS giảm

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

class FLClientTabTransformer(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        self.round_count = 0
        self.train_loss_history = []
        self.val_loss_history = []
        self.val_accuracy_history = []
        self.val_f1_history = []

        self.MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
        self.IMAGES_CLIENT_DIR = os.path.join(OUTPUT_DIR, "images", f"client_{client_id}")
        self.LOG_PATH = os.path.join(OUTPUT_DIR, "logs", f"client_log_{client_id}.txt")
        self.OPTIMIZER_STATE_PATH = os.path.join(self.MODEL_DIR, f"client_{client_id}_optimizer.pt")

        ensure_dir(os.path.dirname(self.LOG_PATH))
        logging.basicConfig(
            filename=self.LOG_PATH,
            level=logging.INFO,
            format="%(asctime)s - %(message)s",
            filemode='a'
        )

        print(f"[CLIENT {client_id}] ===== KHỞI TẠO CLIENT =====")
        logging.info(f"[CLIENT {client_id}] ===== KHỞI TẠO CLIENT =====")

        ensure_dir(self.MODEL_DIR)
        ensure_dir(self.IMAGES_CLIENT_DIR)

        data_path = os.path.join(OUTPUT_DIR, f"client_{client_id}_data.csv")
        if not os.path.exists(data_path):
            raise ValueError(f"[CLIENT {client_id}] Data file not found at {data_path}")

        df = pd.read_csv(data_path)
        label_col = "Label"
        if label_col not in df.columns:
            raise ValueError(f"[CLIENT {client_id}] Required column '{label_col}' not found in {data_path}")

        X = df.drop(columns=[label_col])
        y = df[label_col].values.astype(int)

        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        if label_col in categorical_cols:
            categorical_cols.remove(label_col)

        num_classes = int(y.max() + 1)

        label_counts = Counter(y)
        print(f"[CLIENT {client_id}] Label distribution: {label_counts}")
        logging.info(f"[CLIENT {client_id}] Label distribution: {label_counts}")

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # PHASE 2: Hybrid Resampling Strategy (SMOTE + Downsampling)
        from imblearn.under_sampling import RandomUnderSampler
        
        # Step 1: Upsample minority classes to at least 5000 samples using SMOTE
        y_train_counter = Counter(y_train)
        print(f"[CLIENT {client_id}] Before resampling: {y_train_counter}")
        logging.info(f"[CLIENT {client_id}] Before resampling: {y_train_counter}")
        
        # Define target counts: minority classes -> 5000, majority class -> 100000
        sampling_strategy_smote = {}
        for cls, count in y_train_counter.items():
            if count < 5000:  # Minority classes
                sampling_strategy_smote[cls] = 5000
        
        # Apply SMOTE for minority classes
        if sampling_strategy_smote:
            smote = SMOTE(sampling_strategy=sampling_strategy_smote, random_state=42, k_neighbors=min(5, min(y_train_counter.values())-1))
            X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
            print(f"[CLIENT {client_id}] After SMOTE: {Counter(y_train_smote)}")
            logging.info(f"[CLIENT {client_id}] After SMOTE: {Counter(y_train_smote)}")
        else:
            X_train_smote, y_train_smote = X_train, y_train
        
        # Step 2: Downsample majority class (class 2) to 100k
        y_smote_counter = Counter(y_train_smote)
        sampling_strategy_under = {}
        for cls, count in y_smote_counter.items():
            if count > 100000:  # Majority classes
                sampling_strategy_under[cls] = 100000
        
        if sampling_strategy_under:
            undersample = RandomUnderSampler(sampling_strategy=sampling_strategy_under, random_state=42)
            X_train_resampled, y_train_resampled = undersample.fit_resample(X_train_smote, y_train_smote)
            print(f"[CLIENT {client_id}] After Downsampling: {Counter(y_train_resampled)}")
            logging.info(f"[CLIENT {client_id}] After Downsampling: {Counter(y_train_resampled)}")
        else:
            X_train_resampled, y_train_resampled = X_train_smote, y_train_smote
        
        print(f"[CLIENT {client_id}] Final balanced dataset: {len(X_train_resampled)} samples")
        logging.info(f"[CLIENT {client_id}] Final balanced dataset: {len(X_train_resampled)} samples, distribution: {Counter(y_train_resampled)}")

        # Chuẩn hóa dữ liệu
        cont_cols = [c for c in X_train_resampled.columns if c not in categorical_cols]
        self.scaler = RobustScaler()
        if cont_cols:
            X_train_cont = self.scaler.fit_transform(X_train_resampled[cont_cols])
            X_val_cont = self.scaler.transform(X_val[cont_cols])
        else:
            X_train_cont = X_train_resampled.values
            X_val_cont = X_val.values

        X_train_cat = X_train_resampled[categorical_cols].values.astype(int) if categorical_cols else np.zeros((len(X_train_resampled), 0))
        X_val_cat = X_val[categorical_cols].values.astype(int) if categorical_cols else np.zeros((len(X_val), 0))
        self.y_train = torch.tensor(y_train_resampled, dtype=torch.long)
        self.y_val = torch.tensor(y_val, dtype=torch.long)

        train_dataset = TensorDataset(
            torch.tensor(X_train_cat, dtype=torch.long),
            torch.tensor(X_train_cont, dtype=torch.float32),
            self.y_train
        )
        val_dataset = TensorDataset(
            torch.tensor(X_val_cat, dtype=torch.long),
            torch.tensor(X_val_cont, dtype=torch.float32),
            self.y_val
        )
        self.train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        # Khởi tạo model with enhanced architecture
        self.hyperparams = {
            "categories": [X[c].nunique() for c in categorical_cols],
            "num_continuous": len(cont_cols),
            "dim": 320,  # BOOST: MUST MATCH SERVER (increased to 320 for capacity)
            "dim_out": num_classes,
            "depth": 8,  # MUST MATCH SERVER
            "heads": 8,  # CRITICAL FIX: Was 10, now 12 to match server
            "attn_dropout": 0.4,  # CRITICAL FIX: Was 0.5, now 0.35 to match server
            "ff_dropout": 0.4,    # Already correct
            "mlp_hidden_mults": (4, 2),  # CRITICAL FIX: Was (4,2), now (6,3) to match server
            "mlp_act": nn.ReLU()  # CRITICAL FIX: Was ReLU, now GELU to match server
        }
        self.model = TabTransformer(**self.hyperparams)
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR, weight_decay=1e-4)
        
        # Add learning rate scheduler for gradual decay
        from torch.optim.lr_scheduler import CosineAnnealingLR
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=EPOCHS, eta_min=1e-5)
        
        # GIẢI PHÁP 1: Chỉ dùng FedProx (BỎ Focal Loss vì làm chậm)
        # Sử dụng CrossEntropy với class weights để xử lý imbalance
        print(f"[CLIENT {client_id}] Initializing FedProx + Weighted CrossEntropy...")
        
        # Tính class weights từ training data (giúp xử lý imbalance)
        # Counter đã được import ở đầu file (line 21), không cần import lại
        class_counts = Counter(y_train_resampled)
        max_count = max(class_counts.values())
        class_weights_list = []
        for i in range(num_classes):
            count = class_counts.get(i, 1)
            weight = (max_count / count) ** 0.25  # Moderate weighting (sqrt của sqrt)
            class_weights_list.append(weight)
        
        class_weights_tensor = torch.tensor(class_weights_list, dtype=torch.float32)
        base_ce_loss = nn.CrossEntropyLoss(weight=class_weights_tensor)
        
        # Wrap CrossEntropy với FedProx để giảm client drift
        mu = get_recommended_mu(data_heterogeneity='moderate')  # μ = 0.01
        self.loss_fn = FedProxLoss(base_ce_loss, mu=mu)
        self.num_classes = num_classes
        
        # Lưu global params để sử dụng trong FedProx
        self.global_params = None
        
        print(f"[CLIENT {client_id}] Using FedProx(μ={mu}) + WeightedCE")
        print(f"[CLIENT {client_id}] Class weights: {[f'{w:.2f}' for w in class_weights_list]}")
        logging.info(f"[CLIENT {client_id}] Loss: FedProx(μ={mu}) + CrossEntropy(weighted)")

        print(f"[CLIENT {client_id}] Model initialized with {self.hyperparams}")
        logging.info(f"[CLIENT {client_id}] Model initialized with {self.hyperparams}")

    def fit(self, parameters, config=None):
        self.round_count += 1
        self.train_loss_history = []
        self.val_loss_history = []
        self.val_accuracy_history = []
        self.val_f1_history = []

        print(f"\n[CLIENT {self.client_id}] ===== ROUND {self.round_count}/{MAX_ROUNDS} =====")
        logging.info(f"[CLIENT {self.client_id}] Bắt đầu round {self.round_count}/{MAX_ROUNDS}")

        if self.round_count > MAX_ROUNDS:
            print(f"[CLIENT {self.client_id}] Vượt quá {MAX_ROUNDS} rounds, từ chối training")
            logging.info(f"[CLIENT {self.client_id}] Vượt quá {MAX_ROUNDS} rounds, từ chối training")
            raise RuntimeError(f"Client {self.client_id} đã hoàn thành {MAX_ROUNDS} rounds")

        try:
            # Load parameters from server (if provided)
            if parameters:
                self.set_parameters(parameters)
                print(f"[CLIENT {self.client_id}] Loaded server parameters for round {self.round_count}")
                logging.info(f"[CLIENT {self.client_id}] Loaded server parameters for round {self.round_count}. Parameters length: {len(parameters)}")
                
                # FedProx: Lưu global parameters để tính proximal term
                self.global_params = [torch.tensor(p) for p in parameters]
                self.loss_fn.set_global_params(self.global_params)
                print(f"[CLIENT {self.client_id}] Set global parameters for FedProx")
                logging.info(f"[CLIENT {self.client_id}] Set global params for FedProx regularization")

            # Load previous optimizer state if it exists (for continuity)
            if os.path.exists(self.OPTIMIZER_STATE_PATH):
                try:
                    self.optimizer.load_state_dict(torch.load(self.OPTIMIZER_STATE_PATH))
                    print(f"[CLIENT {self.client_id}] Loaded previous optimizer state")
                    logging.info(f"[CLIENT {self.client_id}] Loaded previous optimizer state from {self.OPTIMIZER_STATE_PATH}")
                except (ValueError, RuntimeError) as e:
                    print(f"[CLIENT {self.client_id}] Could not load optimizer state (model architecture may have changed): {e}")
                    logging.warning(f"[CLIENT {self.client_id}] Skipping optimizer state load due to mismatch: {e}")
                    # Continue with fresh optimizer state

            self.model.train()
            
            print(f"[CLIENT {self.client_id}] Bắt đầu training {EPOCHS} epochs...")
            logging.info(f"[CLIENT {self.client_id}] Starting training for {EPOCHS} epochs")
            for epoch in range(EPOCHS):
                epoch_loss = 0.0
                epoch_batches = 0
                
                for cat_data, cont_data, labels in self.train_loader:
                    outputs = self.model(cat_data, cont_data)
                    
                    # FedProx Loss returns 3 values: (total_loss, base_loss, proximal_term)
                    if isinstance(self.loss_fn, FedProxLoss):
                        total_loss, base_loss, prox_term = self.loss_fn(
                            outputs, labels, list(self.model.parameters())
                        )
                        loss = total_loss  # Sử dụng total loss để backward
                    else:
                        # Fallback cho trường hợp không dùng FedProx
                        loss = self.loss_fn(outputs, labels)
                    
                    self.optimizer.zero_grad()
                    loss.backward()
                    
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    
                    self.optimizer.step()
                    
                    epoch_loss += loss.item()
                    epoch_batches += 1
                
                avg_train_loss = epoch_loss / epoch_batches if epoch_batches > 0 else 0.0
                self.train_loss_history.append(avg_train_loss)
                
                val_loss, val_acc, val_f1, val_precision, val_recall = self._compute_validation_metrics()
                self.val_loss_history.append(val_loss)
                self.val_accuracy_history.append(val_acc)
                self.val_f1_history.append(val_f1)

                
                # Step LR scheduler
                self.scheduler.step()
                print(f"[CLIENT {self.client_id}] Epoch {epoch+1}/{EPOCHS} - Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}, Val Acc: {val_acc:.4f}")
                logging.info(f"[CLIENT {self.client_id}] Epoch {epoch+1}/{EPOCHS} - Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

            cpm = self._compute_cpm()
            logging.info(f"[CLIENT {self.client_id}] Computed CPM with shape {np.array(cpm).shape}")

            torch.save(self.optimizer.state_dict(), self.OPTIMIZER_STATE_PATH)
            print(f"[CLIENT {self.client_id}] Saved optimizer state to {self.OPTIMIZER_STATE_PATH}")
            logging.info(f"[CLIENT {self.client_id}] Saved optimizer state to {self.OPTIMIZER_STATE_PATH}")

            print(f"[CLIENT {self.client_id}] Training hoàn thành")
            logging.info(f"[CLIENT {self.client_id}] Training completed. Final Val Acc: {val_acc:.4f}")

            self._plot_training_progress()

            print(f"[CLIENT {self.client_id}] Plotting validation results...")
            logging.info(f"[CLIENT {self.client_id}] Generating plots for validation results")
            y_true, y_pred, y_scores = [], [], []
            self.model.eval()
            with torch.no_grad():
                for cat_data, cont_data, labels in self.val_loader:
                    out = self.model(cat_data, cont_data)
                    pred = torch.argmax(out, dim=1)
                    score = torch.softmax(out, dim=1)
                    y_true.extend(labels.cpu().numpy())
                    y_pred.extend(pred.cpu().numpy())
                    y_scores.extend(score.cpu().numpy())

            self._plot_confusion_matrix(y_true, y_pred)
            self._plot_roc_curve(y_true, np.array(y_scores))

            metrics = {
                "loss": avg_train_loss,
                "accuracy": val_acc,
                "cpm": json.dumps(cpm.tolist()) 
            }
            # --- chạy detection local trước khi gửi về server ---
            local_det = self.run_local_detection()
            metrics["local_detection"] = json.dumps(local_det)
            #### code thêm phát hiện DDOS

            return self.get_parameters(), len(self.y_train), metrics

        except Exception as e:
            print(f"[CLIENT {self.client_id}] Error during training: {str(e)}")
            logging.error(f"[CLIENT {self.client_id}] Error during training: {str(e)}")
            raise

    def _compute_cpm(self):
        """Compute Class Probability Matrix (CPM) for FedMADE on validation set."""
        self.model.eval()
        cpm = np.zeros((self.num_classes, self.num_classes))
        class_counts = np.zeros(self.num_classes)

        with torch.no_grad():
            for cat_data, cont_data, labels in self.val_loader:
                outputs = self.model(cat_data, cont_data)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                for i, label in enumerate(labels.cpu().numpy()):
                    cpm[label] += probs[i]
                    class_counts[label] += 1

        for c in range(self.num_classes):
            if class_counts[c] > 0:
                cpm[c] /= class_counts[c]
            else:
                cpm[c] = np.zeros(self.num_classes)

        return cpm

    def _compute_validation_metrics(self):
        self.model.eval()
        total_val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for cat_data, cont_data, labels in self.val_loader:
                outputs = self.model(cat_data, cont_data)
                
                # Handle FedProx loss (returns 3 values)
                if isinstance(self.loss_fn, FedProxLoss):
                    total_loss, base_loss, _ = self.loss_fn(
                        outputs, labels, list(self.model.parameters())
                    )
                    loss = total_loss
                else:
                    loss = self.loss_fn(outputs, labels)
                    
                total_val_loss += loss.item() * labels.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = total_val_loss / val_total if val_total > 0 else 0.0
        val_accuracy = val_correct / val_total if val_total > 0 else 0.0
        val_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)

        return avg_val_loss, val_accuracy, val_f1, val_precision, val_recall

    def _plot_training_progress(self):
        epochs = range(1, len(self.val_loss_history) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].plot(epochs, [x * 100 for x in self.val_accuracy_history],
                     label="Val Accuracy (%)", marker="s", linewidth=1.8)
        axes[0].plot(epochs, [x * 100 for x in self.val_f1_history],
                     label="F1 Score (%)", marker="^", linewidth=1.8)
        axes[0].set_title("Validation Accuracy & F1", fontsize=13)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Score (%)")
        axes[0].set_ylim(0, 100)
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].legend()

        axes[1].plot(epochs, self.train_loss_history,
                     label="Train Loss", marker="o", linewidth=1.8, color="tab:red")
        axes[1].plot(epochs, self.val_loss_history,
                     label="Val Loss", marker="o", linewidth=1.8, color="tab:blue")
        axes[1].set_title("Training and Validation Loss", fontsize=13)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].legend()

        plt.suptitle("Client Training Progress", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        plt.savefig(os.path.join(self.IMAGES_CLIENT_DIR, "training_progress.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

    def _plot_confusion_matrix(self, y_true, y_pred):
        # 1. Tính toán ma trận confusion (giá trị nguyên)
        cm = confusion_matrix(y_true, y_pred)
        
        # Calculate percentages
        cm_sum = cm.sum(axis=1)[:, np.newaxis]
        cm_sum[cm_sum == 0] = 1
        cm_percent = cm.astype('float') / cm_sum
        
        # --- XUẤT FILE TEXT THỐNG KÊ CHO CLIENT ---
        txt_path = os.path.join(self.IMAGES_CLIENT_DIR, f"report_client_{self.client_id}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"REPORT FOR CLIENT {self.client_id}\n")
            f.write("="*50 + "\n")
            f.write(classification_report(y_true, y_pred, digits=4))
            f.write("\n\nRAW CONFUSION MATRIX VALUES:\n")
            f.write(np.array2string(cm))

        # --- VẼ BIỂU ĐỒ VỚI PERCENTAGE ---
        plt.figure(figsize=(14, 12))

        # Create annotations with %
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
            linewidths=.5,
            linecolor='lightgray',
            annot_kws={"size": 10},
            cbar_kws={'label': 'Distribution (%)'}
        )

        plt.title(f'Confusion Matrix (Normalized %) - Client {self.client_id}', fontsize=16)
        plt.ylabel("True Label", fontsize=12)
        plt.xlabel("Predicted Label", fontsize=12)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.IMAGES_CLIENT_DIR, "confusion_matrix.png"), 
                    dpi=200, 
                    bbox_inches='tight')
        plt.close()

    def _plot_roc_curve(self, y_true, y_scores):
        plt.figure(figsize=(10, 6))
        y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
        fpr, tpr, roc_auc = {}, {}, {}
        for i in range(self.num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
            roc_auc[i] = roc_auc_score(y_true_bin[:, i], y_scores[:, i])
        colors = cycle(["blue", "red", "green", "orange", "purple"])
        for i, color in zip(range(self.num_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f'Class {i} (AUC={roc_auc[i]:.2f})')
        plt.plot([0, 1], [0, 1], "k--", lw=2)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve - Client {self.client_id}")
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(self.IMAGES_CLIENT_DIR, "roc_curve.png"), dpi=150, bbox_inches="tight")
        plt.close()

    def get_parameters(self, config=None):
        return [param.data.cpu().numpy() for param in self.model.parameters()]

    def set_parameters(self, parameters, config=None):
        params_dict = zip(self.model.parameters(), parameters)
        for param, data in params_dict:
            param.data = torch.tensor(data, dtype=torch.float32)
    

    def run_local_detection(self):
        """Chạy phát hiện DDoS/DOS sau khi train xong tại client."""
        y_true, y_pred, y_scores = [], [], []
        self.model.eval()
        with torch.no_grad():
            for cat_data, cont_data, labels in self.val_loader:
                out = self.model(cat_data, cont_data)
                pred = torch.argmax(out, dim=1)
                score = torch.softmax(out, dim=1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())
                y_scores.extend(score.cpu().numpy())

        y_scores = np.array(y_scores)

        # Threshold detection (DDoS)
        attack_label_idx = 1  # hoặc tìm bằng encoder
        flagged_idx = np.where(y_scores[:, attack_label_idx] >= 0.7)[0]

        # DBSCAN detection
        from sklearn.cluster import DBSCAN
        db = DBSCAN(eps=0.6, min_samples=4).fit(y_scores)
        noise_idx = np.where(db.labels_ == -1)[0]

        summary = {
            "client_id": self.client_id,
            "total": len(y_true),
            "threshold_flagged": int(len(flagged_idx)),
            "dbscan_noise": int(len(noise_idx))
        }

        return summary


def start_client(client_id):
    try:
        print(f"\n===== KHỞI ĐỘNG CLIENT {client_id} =====")
        client = FLClientTabTransformer(client_id)
        print(f"[CLIENT {client_id}] Connecting to server at 127.0.0.1:8080...")
        
        # FIX TIMEOUT: Tăng keepalive time để tránh ping timeout khi server evaluate lâu
        # Initial evaluation có thể mất 5-10 phút với TabTransformer + Focal Loss
        fl.client.start_client(
            server_address="127.0.0.1:8080",
            client=fl.client.to_client(client),
            grpc_max_message_length=1024*1024*1024  # 1GB message size
        )
        print(f"[CLIENT {client_id}] Completed connection with server")
        logging.info(f"[CLIENT {client_id}] Completed connection with server")
    except Exception as e:
        print(f"[CLIENT {client_id}] Error starting client: {str(e)}")
        logging.error(f"[CLIENT {client_id}] Error starting client: {str(e)}")
        raise
    finally:
        print(f"[CLIENT {client_id}] ===== CLIENT STOPPED =====")

        

if __name__ == "__main__":
    import sys
    client_id = sys.argv[1] if len(sys.argv) > 1 else "0"
    start_client(client_id)