import time
from threading import Thread
from collections import defaultdict
import logging
import socket
from scapy.all import sniff, IP, TCP, UDP, ICMP
import pandas as pd
import numpy as np
import joblib
import os
from models_abstraction import ModelFactory

logger = logging.getLogger('DDoSDetector')

class TrafficAnalyzer:
    def __init__(self, interface, window_size=1, detector=None):
        self.interface = interface
        self.window_size = window_size
        self.flows = defaultdict(list)
        self.start_time = time.time()
        self.model = self.load_model()
        self.detector = detector
        self.running = True
        self.local_ip = socket.gethostbyname(socket.gethostname())
        logger.info(f"Local IP for filtering: {self.local_ip}")

    def load_model(self):
        # Try TabTransformer first (priority model), fallback to RandomForest
        model_candidates = [
            ("models/model_tabtransformer.pt", "TabTransformer"),
            ("models/model_rf.pkl", "RandomForest")
        ]
        
        scaler_path = os.path.join("models", "scaler.pkl")
        encoder_path = os.path.join("models", "label_encoder.pkl")
        
        # Check scaler and encoder first
        for path in [scaler_path, encoder_path]:
            if not os.path.exists(path):
                logger.warning(f"Không tìm thấy tệp: {path}")
                return None
            if os.path.getsize(path) == 0:
                logger.warning(f"Tệp {path} bị rỗng")
                return None
        
        # Try each model candidate
        for candidate_path, candidate_type in model_candidates:
            if not os.path.exists(candidate_path) or os.path.getsize(candidate_path) == 0:
                logger.debug(f"Skipping {candidate_type} model: file not found or empty")
                continue
            
            try:
                logger.info(f"Attempting to load {candidate_type} model from {candidate_path}")
                logger.info(f"Loading scaler from {scaler_path}, encoder from {encoder_path}")
                
                # Use ModelFactory to load model (auto-detects type from extension)
                config_path = os.path.dirname(candidate_path)
                model = ModelFactory.create(candidate_path, config_path)
                
                scaler = joblib.load(scaler_path)
                label_encoder = joblib.load(encoder_path)
                
                logger.info(f"Successfully loaded {candidate_type} model, scaler, and label encoder")
                
                self.scaler = scaler
                self.label_encoder = label_encoder
                return model
            except Exception as e:
                logger.warning(f"Failed to load {candidate_type} model from {candidate_path}: {e}")
                logger.info(f"Falling back to next model candidate...")
                continue
        
        logger.error("Failed to load any model (tried all candidates)")
        return None

    def packet_callback(self, packet):
        try:
            if not self.running:
                return
                
            if IP not in packet:
                return

            src_ip = packet[IP].src
            dst_ip = packet[IP].dst
            protocol = 'TCP' if TCP in packet else 'UDP' if UDP in packet else 'ICMP' if ICMP in packet else 'Other'
            src_port = packet[TCP].sport if TCP in packet else packet[UDP].sport if UDP in packet else 0
            dst_port = packet[TCP].dport if TCP in packet else packet[UDP].dport if UDP in packet else 0
            flow_id = f"{src_ip}:{src_port}-{dst_ip}:{dst_port}-{protocol}"
            
            logger.debug(f"Captured packet: {src_ip}:{src_port} -> {dst_ip}:{dst_port}, Protocol: {protocol}, Size: {len(packet)} bytes")

            pkt_data = {
                'timestamp': time.time(),
                'src_ip': src_ip,
                'dst_ip': dst_ip,
                'src_port': src_port,
                'dst_port': dst_port,
                'packet_length': len(packet),
                'ip_header_len': packet[IP].ihl * 4,
                'tcp_header_len': packet[TCP].dataofs * 4 if TCP in packet else 0,
                'init_win': packet[TCP].window if TCP in packet else 0,
                'is_http': (dst_port == 80 or src_port == 80 or dst_port == 443 or src_port == 443),
                'ttl': packet[IP].ttl if IP in packet else 0,
                'flags': packet[TCP].flags if TCP in packet else 0
            }
            
            self.flows[flow_id].append(pkt_data)

            # Process flow when we have enough packets or time window expires
            if len(self.flows[flow_id]) >= 60 or (time.time() - self.start_time >= 1.0):
                logger.debug(f"Processing flow {flow_id} with {len(self.flows[flow_id])} packets")
                self._process_flows_for_single_flow(flow_id)
                self.start_time = time.time()

        except Exception as e:
            logger.error(f"Error in packet_callback: {e}", exc_info=True)

    def _process_flows_for_single_flow(self, flow_id):
        if flow_id in self.flows:
            features_by_flow = self.extract_features_by_flow(flow_id)
            self.process_and_predict(features_by_flow)
            del self.flows[flow_id]

    def extract_features_by_flow(self, flow_id=None):
        features_by_flow = {}
        
        if flow_id:
            if flow_id in self.flows:
                target_flows = [(flow_id, self.flows[flow_id])]
            else:
                return features_by_flow
        else:
            target_flows = self.flows.items()
        
        for fid, packets in target_flows:
            total_packets = len(packets)
            if total_packets == 0:
                continue

            timestamps = sorted(pkt['timestamp'] for pkt in packets)
            time_span = max(timestamps) - min(timestamps) if len(timestamps) > 1 else self.window_size
            time_span = max(time_span, 0.001)
            
            flow_packets_s = total_packets / time_span
            total_bytes = sum(pkt['packet_length'] for pkt in packets)
            flow_bytes_s = total_bytes / time_span

            src_ip = packets[0]['src_ip']
            dst_ip = packets[0]['dst_ip']
            
            header_length = sum(pkt['ip_header_len'] + pkt['tcp_header_len'] for pkt in packets)
            
            # Determine protocol based on packet data
            # Check if we have TCP packets (tcp_header_len > 0)
            has_tcp = any(pkt.get('tcp_header_len', 0) > 0 for pkt in packets)
            # Check if we have UDP packets (src_port or dst_port > 0 and no TCP)
            has_udp = any((pkt.get('src_port', 0) > 0 or pkt.get('dst_port', 0) > 0) and not has_tcp for pkt in packets)
            # Check for ICMP (typically port 0 and specific characteristics)
            has_icmp = any(pkt.get('src_port', 0) == 0 and pkt.get('dst_port', 0) == 0 and not has_tcp for pkt in packets)
            
            if has_tcp:
                protocol = 'TCP'
            elif has_udp:
                protocol = 'UDP'
            elif has_icmp:
                protocol = 'ICMP'
            else:
                protocol = 'Other'
            
            fin_flag = 1 if any(pkt.get('flags', 0) & 0x01 for pkt in packets) else 0
            syn_flag = 1 if any(pkt.get('flags', 0) & 0x02 for pkt in packets) else 0
            rst_flag = 1 if any(pkt.get('flags', 0) & 0x04 for pkt in packets) else 0
            psh_flag = 1 if any(pkt.get('flags', 0) & 0x08 for pkt in packets) else 0
            ack_flag = 1 if any(pkt.get('flags', 0) & 0x10 for pkt in packets) else 0
            
            is_http = 1 if any(pkt['is_http'] for pkt in packets) else 0
            is_https = 1 if any(pkt.get('dst_port') == 443 or pkt.get('src_port') == 443 for pkt in packets) else 0
            
            is_tcp = 1 if protocol == 'TCP' else 0
            is_udp = 1 if protocol == 'UDP' else 0
            is_icmp = 1 if protocol == 'ICMP' else 0
            
            packet_sizes = [pkt['packet_length'] for pkt in packets]
            tot_size = sum(packet_sizes)
            min_size = min(packet_sizes) if packet_sizes else 0
            max_size = max(packet_sizes) if packet_sizes else 0
            avg_size = tot_size / total_packets if total_packets > 0 else 0
            tot_sum = tot_size
            
            iat = np.mean(np.diff(timestamps)) if len(timestamps) > 1 else 0
            
            ttl = max(pkt['ttl'] for pkt in packets) if any(pkt.get('ttl') for pkt in packets) else 0
            std = np.std(packet_sizes) if len(packet_sizes) > 1 else 0
            
            features_by_flow[fid] = {
                'flow id': fid,
                'source ip': src_ip,
                'destination ip': dst_ip,
                'Header_Length': header_length,
                'Protocol Type': protocol,
                'Time_To_Live': ttl,
                'Rate': flow_packets_s,
                'fin_flag_number': fin_flag,
                'syn_flag_number': syn_flag,
                'rst_flag_number': rst_flag,
                'psh_flag_number': psh_flag,
                'ack_flag_number': ack_flag,
                'HTTP': is_http,
                'HTTPS': is_https,
                'TCP': is_tcp,
                'UDP': is_udp,
                'ICMP': is_icmp,
                'Tot sum': tot_sum,
                'Min': min_size,
                'Max': max_size,
                'AVG': avg_size,
                'Std': std,
                'Tot size': tot_size,
                'IAT': iat,
                'Number': total_packets,
                'attack_type': None
            }
        return features_by_flow

    def process_and_predict(self, features_by_flow):
        if not self.model or not self.detector or not self.scaler or not self.label_encoder or not features_by_flow:
            logger.warning("Cannot predict: model, detector, scaler, label_encoder, or features missing")
            return

        from utils import detector_queue
        from queue import Full

        for flow_id, features in features_by_flow.items():
            try:
                # CRITICAL: Use exactly 22 features (no placeholder!) to match training
                feature_vector = [
                    features.get('Header_Length', 0),
                    features.get('Protocol Type', 'Other'),
                    features.get('Time_To_Live', 0),
                    features.get('Rate', 0),
                    features.get('fin_flag_number', 0),
                    features.get('syn_flag_number', 0),
                    features.get('rst_flag_number', 0),
                    features.get('psh_flag_number', 0),
                    features.get('ack_flag_number', 0),
                    features.get('HTTP', 0),
                    features.get('HTTPS', 0),
                    features.get('TCP', 0),
                    features.get('UDP', 0),
                    features.get('ICMP', 0),
                    features.get('Tot sum', 0),
                    features.get('Min', 0),
                    features.get('Max', 0),
                    features.get('AVG', 0),
                    features.get('Std', 0),
                    features.get('Tot size', 0),
                    features.get('IAT', 0),
                    features.get('Number', 0)
                ]
                
                protocol = features.get('Protocol Type', 'Other')
                if protocol not in ['TCP', 'UDP', 'ICMP', 'Other']:
                    protocol = 'Other'
                feature_vector[1] = {'TCP': 1, 'UDP': 2, 'ICMP': 3, 'Other': 0}.get(protocol, 0)
                
                feature_names = [
                    'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate',
                    'fin_flag_number', 'syn_flag_number', 'rst_flag_number', 'psh_flag_number',
                    'ack_flag_number', 'HTTP', 'HTTPS', 'TCP', 'UDP', 'ICMP',
                    'Tot sum', 'Min', 'Max', 'AVG', 'Std', 'Tot size', 'IAT', 'Number'
                ]
                feature_vector_df = pd.DataFrame([feature_vector], columns=feature_names)
                
                # Convert DataFrame to NumPy array to avoid feature names warning
                feature_vector_array = feature_vector_df.values
                
                feature_vector_scaled = self.scaler.transform(feature_vector_array)
                
                # Use the model's predict method (works for both RandomForest and TabTransformer)
                predictions, probabilities = self.model.predict(feature_vector_scaled)
                
                # Get the first prediction and probability
                y_pred_enc = predictions[0] if isinstance(predictions, np.ndarray) else predictions
                attack_prob = probabilities[0] if isinstance(probabilities, np.ndarray) else probabilities
                
                attack_type = self.label_encoder.inverse_transform([y_pred_enc])[0]
                
                # Get max probability for this prediction
                max_prob = attack_prob.max() if isinstance(attack_prob, np.ndarray) else max(attack_prob) if isinstance(attack_prob, (list, tuple)) else attack_prob
                
                # IMPORTANT: Add thresholds to reduce false positives
                # Only consider it an attack if:
                # 1. Model predicts attack class (not benign)
                # 2. Confidence is high (probability > 0.65) AND rate >= 150 packets/s
                # 3. OR rate is abnormally high (>= 150 packets/s for legitimate DDoS)
                rate = features.get('Rate', 0)
                protocol = features.get('Protocol Type', 'Other')
                
                # Fix label for flood attacks: if rate is very high, it should be DDoS/DoS, not brute force
                # hping3 flood attacks typically have very high packet rates
                if attack_type == 'brute force' and rate > 50:  # High rate indicates flood attack
                    # Determine if it's DDoS (distributed) or DoS (single source)
                    # For now, use "ddos" for high-rate flood attacks
                    attack_type = 'ddos'
                    logger.debug(f"Overriding attack type from 'brute force' to 'ddos' due to high rate ({rate:.2f} packets/s)")
                
                # Determine if this is truly an attack
                # Filter out low-rate traffic (< 150 packets/s) to reduce false positives at startup
                is_attack = False
                if attack_type != 'benign':
                    if rate >= 150:  # Only consider high-rate traffic as potential attacks
                        # High-rate traffic (>= 150 packets/s) with attack prediction
                        # Consider it an attack if confidence is reasonable
                        if max_prob > 0.65:  # High confidence attack with high rate
                            is_attack = True
                        else:
                            # Lower confidence but high rate - still consider as potential attack
                            # since rate >= 150 is already a strong indicator
                            is_attack = True
                    else:
                        # Low rate traffic (< 150 packets/s) - treat as benign to avoid false positives
                        attack_type = 'benign'
                        is_attack = False
                        logger.debug(f"Ignoring low-rate traffic as potential attack: Rate={rate:.2f} packets/s < 150 threshold")
                else:
                    # Model predicted benign - not an attack
                    is_attack = False
                
                priority = 1 if is_attack else 0
                
                features['attack_type'] = attack_type
                
                # Log with appropriate level based on attack status
                if is_attack:
                    logger.warning(f"⚠️ ATTACK DETECTED! Flow: {flow_id}, Type: {attack_type}, "
                                 f"Source: {features['source ip']}, Rate: {rate:.2f} packets/s, Confidence: {max_prob:.2f}")
                else:
                    logger.debug(f"Processed flow {flow_id}: Src={features['source ip']}, Dst={features['destination ip']}, "
                               f"Rate={rate:.2f} packets/s, Pred={attack_type}, Prob={max_prob:.2f} (benign - below threshold)")
                
                try:
                    detector_queue.put((features, is_attack, priority), block=False)
                except Full:
                    logger.warning(f"Queue full, dropping flow {flow_id}")
                    detector_queue.get()
                    detector_queue.put((features, is_attack, priority), block=False)
            except Exception as e:
                logger.error(f"Error predicting for flow {flow_id}: {e}", exc_info=True)

    def start_capture(self):
        try:
            bpf_filter = f"not host {self.local_ip}"
            logger.info(f"Starting packet capture on {self.interface} with filter: {bpf_filter}")
            sniff(iface=self.interface, prn=self.packet_callback, filter=bpf_filter, store=0, 
                  stop_filter=lambda x: not self.running)
        except Exception as e:
            logger.error(f"Error in start_capture: {e}", exc_info=True)

    def shutdown(self):
        self.running = False

def run_traffic_analyzer(analyzer):
    try:
        logger.info(f"Starting TrafficAnalyzer on interface: {analyzer.interface}")
        analyzer.start_capture()
    except Exception as e:
        logger.error(f"Error in run_traffic_analyzer: {e}", exc_info=True)