import pandas as pd
import dask.dataframe as dd
import numpy as np
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.cluster import KMeans
import logging
import os
import json
from typing import Optional, Dict

def filter_labels(df, labels_to_drop):
    """Filter out specified labels from dataset
    
    Args:
        df: DataFrame with 'Label' column
        labels_to_drop: List of labels to drop (can be strings or numbers)
    
    Returns:
        Filtered DataFrame
    """
    if not labels_to_drop or len(labels_to_drop) == 0:
        return df
    
    original_count = len(df)
    
    # Normalize labels in dataset for comparison
    df_labels_normalized = df['Label'].astype(str).str.lower().str.strip()
    labels_to_drop_normalized = [str(label).lower().strip() for label in labels_to_drop]
    
    # Filter
    mask = ~df_labels_normalized.isin(labels_to_drop_normalized)
    df_filtered = df[mask].copy()
    dropped_count = original_count - len(df_filtered)
    
    if dropped_count > 0:
        logging.info(f"Filtered out {dropped_count} samples with labels: {labels_to_drop}")
        print(f"[DATA] Filtered out {dropped_count:,} samples with labels: {labels_to_drop}")
        print(f"[DATA] Remaining samples: {len(df_filtered):,} (from {original_count:,})")
    
    return df_filtered


def load_and_process_data(file_path: str, feature_config: Optional[Dict] = None, labels_to_drop: Optional[list] = None):
    """Load and process data with optional feature configuration.
    
    Args:
        file_path: Path to CSV dataset
        feature_config: Optional dict with 'features' and 'categorical_features' keys
                       If None, uses all features from the dataset
        labels_to_drop: Optional list of labels to filter out (e.g., [0] or ['0', 'benign'])
    """
    logging.info(f"Starting data processing for file: {file_path}")
    
    if labels_to_drop:
        logging.info(f"Will filter out labels: {labels_to_drop}")
        print(f"[DATA] Will filter out labels: {labels_to_drop}")
    
    # Log feature configuration source
    if feature_config:
        logging.info(f"Using custom feature config: {len(feature_config.get('features', []))} features")
        print(f"[DATA] Using custom feature configuration: {len(feature_config.get('features', []))} features")
    else:
        logging.info("Using all available features (no config provided)")
        print(f"[DATA] Using all available features (no config provided)")
    
    print(f"[DATA] Reading data: {file_path}")
    try:
        # Define standard column names for CSV files without headers
        COLUMN_NAMES = [
            'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 
            'fin_flag_number', 'syn_flag_number', 'rst_flag_number', 
            'psh_flag_number', 'ack_flag_number', 'ack_count', 
            'syn_count', 'fin_count', 'rst_count', 'HTTP', 'HTTPS', 
            'DNS', 'Telnet', 'SSH', 'TCP', 'UDP', 'ICMP', 
            'Tot sum', 'Min', 'Max', 'AVG', 'Std', 'Tot size', 
            'IAT', 'Number', 'Variance', 'Label'
        ]
        
        logging.info("Reading sample data to check for headers")
        sample = pd.read_csv(file_path, nrows=5)
        
        # Check if the file has headers by verifying if 'Label' column exists
        has_header = 'Label' in sample.columns
        
        if has_header:
            logging.info("File has headers, reading normally")
            sample = pd.read_csv(file_path, nrows=500)
            dtypes = {col: "str" if sample[col].dtype == "object" else "float64" for col in sample.columns}
            df = dd.read_csv(file_path, dtype=dtypes).compute()
        else:
            logging.info("File has NO headers, applying standard column names")
            print(f"[DATA] No headers detected, applying standard column names")
            # Read without header and assign column names
            sample = pd.read_csv(file_path, header=None, nrows=500, names=COLUMN_NAMES)
            dtypes = {col: "str" if sample[col].dtype == "object" else "float64" for col in sample.columns}
            df = dd.read_csv(file_path, header=None, names=COLUMN_NAMES, dtype=dtypes).compute()
        
        if df.empty:
            logging.error("Dataframe is empty after reading")
            raise ValueError("Dataframe is empty after reading.")
        logging.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
        print(f"[DATA] Total rows: {len(df)}")

        logging.info("Replacing infinite values with NaN and dropping NaN rows")
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        if df.empty:
            logging.error("Dataframe is empty after dropping NaN")
            raise ValueError("Dataframe is empty after dropping NaN.")
        logging.info(f"Rows after dropping NaN: {len(df)}")
        print(f"[DATA] After dropping NaN: {len(df)}")

        large_value_cols = ['Rate', 'Tot sum', 'Max', 'AVG', 'Std', 'Tot size', 'Variance']
        logging.info(f"Applying log transformation to columns: {large_value_cols}")
        for col in large_value_cols:
            if col in df.columns:
                logging.info(f"Starting log transformation for column: {col}")
                df[col] = np.log1p(df[col].clip(lower=0))
                logging.info(f"Completed log transformation for column: {col}")
                print(f"[DATA] Applied log-transform to column: {col}")

        numeric_cols = df.select_dtypes(include=['float64']).columns
        logging.info(f"Numeric columns: {numeric_cols.tolist()}")
        for col in numeric_cols:
            min_val, max_val = df[col].min(), df[col].max()
            logging.info(f"Column {col}: min={min_val:.4f}, max={max_val:.4f}")
            print(f"[DATA] Column {col}: min={min_val:.4f}, max={max_val:.4f}")

        logging.info("Processing labels: converting to lowercase and stripping whitespace")
        df["Label"] = df["Label"].str.lower().str.strip()
        
        # Filter labels if specified
        if labels_to_drop:
            df = filter_labels(df, labels_to_drop)
            if len(df) == 0:
                error_msg = "All samples were filtered out. Check labels_to_drop parameter."
                logging.error(error_msg)
                raise ValueError(error_msg)
        
        le = LabelEncoder()
        y = le.fit_transform(df["Label"])
        num_classes = len(le.classes_)
        label_counts = np.bincount(y).tolist()
        logging.info(f"Encoded labels: {num_classes} classes, distribution: {label_counts}")
        logging.info(f"Label classes: {le.classes_.tolist()}")
        print(f"[DATA] Number of classes: {num_classes}, Distribution: {np.bincount(y)}")

        # Apply feature selection if config provided
        if feature_config and 'features' in feature_config:
            # Filter to only selected features
            selected_features = feature_config['features']
            
            # Validate that all selected features exist
            missing_features = [f for f in selected_features if f not in df.columns and f != 'Label']
            if missing_features:
                error_msg = f"Features not found in dataset: {missing_features}"
                logging.error(error_msg)
                raise ValueError(error_msg)
            
            # Use configured categorical features
            if 'categorical_features' in feature_config:
                categorical_cols = [f for f in feature_config['categorical_features'] if f in selected_features]
            else:
                # Auto-detect from selected features
                categorical_cols = df[selected_features].select_dtypes(include=['object']).columns.tolist()
            
            feature_cols = selected_features
            logging.info(f"Applied feature selection: {len(feature_cols)} features from config")
            print(f"[DATA] Applied feature selection: {len(feature_cols)} features")
        else:
            # Use all features (backward compatibility)
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            if "Label" in categorical_cols:
                categorical_cols.remove("Label")
            if "Label_Original" in categorical_cols:
                categorical_cols.remove("Label_Original")
            # Exclude Label, Label_enc, and Label_Original from feature columns
            feature_cols = [c for c in df.columns if c not in ["Label", "Label_enc", "Label_Original"]]
            logging.info(f"Using all {len(feature_cols)} features (no config filtering)")
        
        logging.info(f"Categorical columns: {categorical_cols}")
        print(f"[DATA] Categorical columns: {categorical_cols}")
        
        X = df[feature_cols]
        logging.info(f"Feature columns: {feature_cols}")
        logging.info(f"Feature matrix: {len(X)} samples, {len(feature_cols)} features")
        print(f"[DATA] Features: {feature_cols}")
        print(f"[DATA] Data: {len(X)} samples")

        if len(X) > 0:
            logging.info("Starting KMeans clustering with 3 clusters")
            kmeans = KMeans(n_clusters=3, random_state=42)
            cluster_labels = kmeans.fit_predict(X[numeric_cols])
            cluster_counts = np.bincount(cluster_labels).tolist()
            logging.info(f"KMeans clustering completed. Cluster distribution: {cluster_counts}")
            print(f"[DATA] KMeans clustering: {np.bincount(cluster_labels)}")
        else:
            logging.warning("No data for clustering, assigning zero cluster labels")
            cluster_labels = np.zeros(len(X), dtype=int)

        logging.info("Data processing completed successfully")
        return X, y, categorical_cols, num_classes, le, cluster_labels
    except Exception as e:
        logging.error(f"Error during data processing: {str(e)}", exc_info=True)
        print(f"[DATA] Data processing error: {str(e)}")
        raise