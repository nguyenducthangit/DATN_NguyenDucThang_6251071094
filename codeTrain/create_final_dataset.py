import pandas as pd

INPUT = '../dataset/train_processed.csv'
OUTPUT = '../dataset/data_train.csv'

LABEL_MAP = {
    # DDoS (12 variants)
    'ddos-ack_fragmentation': 'DDoS',
    'ddos-udp_flood': 'DDoS',
    'ddos-slowloris': 'DDoS',
    'ddos-icmp_flood': 'DDoS',
    'ddos-rstfinflood': 'DDoS',
    'ddos-pshack_flood': 'DDoS',
    'ddos-http_flood': 'DDoS',
    'ddos-udp_fragmentation': 'DDoS',
    'ddos-tcp_flood': 'DDoS',
    'ddos-syn_flood': 'DDoS',
    'ddos-synonymousip_flood': 'DDoS',
    'ddos-icmp_fragmentation': 'DDoS',
    
    # DoS (4 variants)
    'dos-tcp_flood': 'DoS',
    'dos-http_flood': 'DoS',
    'dos-syn_flood': 'DoS',
    'dos-udp_flood': 'DoS',
    
    # Mirai (3 variants)
    'mirai-greip_flood': 'Mirai',
    'mirai-greeth_flood': 'Mirai',
    'mirai-udpplain': 'Mirai',
    
    # Benign (2 variants)
    'benign': 'Benign',
    'benigntraffic': 'Benign',
    
    # Other (Merged: Brute Force + Recon + Web-based + Spoofing)
    'dictionarybruteforce': 'Other',
    'mitm-arpspoofing': 'Other',
    'dns_spoofing': 'Other',
    'recon-pingsweep': 'Other',
    'recon-osscan': 'Other',
    'vulnerabilityscan': 'Other',
    'recon-portscan': 'Other',
    'recon-hostdiscovery': 'Other',
    'sqlinjection': 'Other',
    'commandinjection': 'Other',
    'backdoor_malware': 'Other',
    'uploading_attack': 'Other',
    'xss': 'Other',
    'browserhijacking': 'Other'
}

print(" Processing: 34 classes → 5 classes...")
print(f"Input:  {INPUT}")
print(f"Output: {OUTPUT}\n")

# Load dataset
df = pd.read_csv(INPUT)

# Auto-detect label column (handle both 'label' and 'Label')
label_col = 'label' if 'label' in df.columns else 'Label'
print(f"✓ Loaded {len(df):,} samples, {df[label_col].nunique()} original classes")

# Normalize labels & apply mapping
df[label_col] = df[label_col].astype(str).str.lower().str.strip()
df[label_col] = df[label_col].map(LABEL_MAP)

# Rename to standard 'Label' for consistency
if label_col == 'label':
    df = df.rename(columns={'label': 'Label'})

# Handle unmapped labels (if any)
unmapped = df['Label'].isna().sum()
if unmapped > 0:
    print(f"  Warning: {unmapped} samples with unmapped labels (will be dropped)")
    df = df.dropna(subset=['Label'])

# Show final distribution
print(f"\n✓ Final: {df['Label'].nunique()} classes")
print("-" * 50)
for label, count in df['Label'].value_counts().items():
    pct = 100 * count / len(df)
    print(f"  {label:12s}: {count:>10,} ({pct:>5.2f}%)")
print("-" * 50)

# Save
df.to_csv(OUTPUT, index=False)
print(f"\n DONE! Saved to: {OUTPUT}")
print(f"   Total samples: {len(df):,}")
print(f"   Classes: {sorted(df['Label'].unique())}")
