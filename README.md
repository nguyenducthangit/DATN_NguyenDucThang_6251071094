# Federated Learning for DDoS Detection System (DATN)

This project implements a decentralized system for detecting DDoS (Distributed Denial of Service) attacks using Federated Learning. The system consists of a model training module and a real-time detection dashboard.

---

## 📂 Project Structure

*   `codeTrain/`: Contains source code for Federated Learning training (Server and Client).
*   `Federated_Learning/DATN/`: Main application directory for detection and UI dashboard.
    *   `app/`: Flask/Dash source code for the application.
    *   `models/`: Stores trained models and checkpoints.
*   `dataset/`: (Optional) Raw data storage for local training.
*   `requirements.txt`: List of Python dependencies for the entire system.

---

## 🛠 Installation Guide

### 1. Prerequisites
*   Python 3.8+
*   It is highly recommended to use a virtual environment (e.g., `venv` or `conda`).

### 2. Dependency Installation
Navigate to the project root and run:
```bash
pip install -r requirements.txt
```

If you only intend to run the Detection Dashboard, you can navigate to the application directory:
```bash
cd Federated_Learning/DATN
pip install -r requirements.txt
```

### 3. Scapy Configuration (Real-time Detection)
The system uses `scapy` for packet sniffing. On Linux/macOS, ensure `tcpdump` is installed:
```bash
# Ubuntu/Debian
sudo apt-get install tcpdump
```

---

## 🚀 Getting Started

### 1. Model Training (Federated Learning)
The system utilizes the **Flower (flwr)** framework.

*   **Step 1: Start the Server**
    ```bash
    python codeTrain/fl_server_rf.py
    ```
*   **Step 2: Start the Clients (Run in multiple terminals)**
    ```bash
    python codeTrain/fl_client_rf.py
    ```

### 2. Running the Detection Dashboard
The application performs real-time packet capture and visualizes alerts on a web interface.

```bash
cd Federated_Learning/DATN/app
python app.py
```
Access the dashboard at: `http://127.0.0.1:8050`.

---

## 📝 Configuration Notes
*   **Network Interface**: Configure the sniffing interface and detection thresholds in `Federated_Learning/DATN/app/config.py`.
*   **Models**: Default models are loaded from the `models/` directory.

---

## 👥 Authors
*   **Developer**: [Your Name]
*   **Project**: Graduation Thesis (DATN) - Federated Learning for DDoS Detection.
