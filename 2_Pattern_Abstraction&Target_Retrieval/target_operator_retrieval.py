import os
import argparse
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer, util

# ================= 1. TSL Parsing Logic =================

def parse_tsl_structured(file_path: str) -> dict:
    """
    Parses a single TSL file into a structured dictionary.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    data = {
        'name': 'unknown',
        'description': '',
        'environments': defaultdict(set),
        'parameters': defaultdict(lambda: defaultdict(set))
    }
    
    lines = [line.strip() for line in content.split('\n') if line.strip()]
    if not lines:
        return data

    # 1. Parse Header
    try:
        # Robust parsing for name/description lines
        for line in lines[:5]: # Check first few lines
            if line.lower().startswith('### operator'):
                data['name'] = line.split(':', 1)[1].strip()
            elif line.lower().startswith('### description'):
                data['description'] = line.split(':', 1)[1].strip()
    except Exception:
        pass

    current_section = None
    current_param = None
    active_section_type = None

    # 2. Parse Body
    for line in lines:
        # Detect Sections
        if 'environments:' in line.lower():
            current_section = data['environments']
            active_section_type = 'environments'
            current_param = None
            continue
        elif 'parameters:' in line.lower():
            current_section = data['parameters']
            active_section_type = 'parameters'
            current_param = None
            continue
        
        # Detect Keys and Values
        if current_section is not None:
            if line.endswith(':'):
                section_name = line[:-1].lower()
                if active_section_type == 'environments':
                    current_param = current_section[section_name]
                elif active_section_type == 'parameters':
                    parts = section_name.split()
                    param_name = parts[0]
                    param_attr = parts[1] if len(parts) > 1 else 'options'
                    current_param = current_section[param_name][param_attr]

            elif current_param is not None:
                # Parse choices/options (clean comments if any)
                item = line.split('[')[0].strip() # Remove constraints like [if...]
                item = item.rstrip('.') # Remove trailing dot
                if item:
                    current_param.add(item)
    return data

def load_all_tsl_data(directory: str) -> list:
    """Loads all TSL files from the directory."""
    if not os.path.exists(directory):
        raise FileNotFoundError(f"TSL Directory not found: {directory}")

    tsl_filepaths = [os.path.join(directory, f) 
                     for f in os.listdir(directory) 
                     if f.lower().endswith('.json') or f.lower().endswith('.txt')]
    
    all_operators_data = []
    print(f"[Info] Found {len(tsl_filepaths)} TSL files.")
    
    for fpath in tsl_filepaths:
        try:
            op_data = parse_tsl_structured(fpath)
            if op_data.get('name', 'unknown') != 'unknown':
                all_operators_data.append(op_data)
        except Exception as e:
            print(f"[Warning] Failed to parse {fpath}: {e}")
    
    return all_operators_data

# ================= 2. Similarity Core (KM Algorithm) =================

def jaccard_similarity(set1: set, set2: set) -> float:
    if not set1 and not set2: return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

def extract_param_info(op_data: dict) -> list:
    """
    Flattens the hierarchical TSL data into a list of parameter entities for alignment.
    """
    param_info_list = []
    
    # Environments
    for env_name, choices in op_data.get('environments', {}).items():
        if choices:
            param_info_list.append({'id': f"env:{env_name}", 'choices': choices})
            
    # Parameters
    params = op_data.get('parameters', {})
    for param_name, attributes in params.items():
        for attr_name, choices in attributes.items():
            if choices:
                param_info_list.append({'id': f"param:{param_name}.{attr_name}", 'choices': choices})
                
    return param_info_list

def calculate_structural_similarity(op1_data: dict, op2_data: dict):
    """
    Calculates structural similarity using the Kuhn-Munkres (Hungarian) Algorithm.
    Ensures global optimal matching between parameters of two operators.
    """
    src_items = extract_param_info(op1_data)
    tgt_items = extract_param_info(op2_data)
    
    n_src, n_tgt = len(src_items), len(tgt_items)
    if n_src == 0 or n_tgt == 0:
        return 0.0, {}

    # Cost Matrix (Negative Jaccard for minimization solver)
    cost_matrix = np.zeros((n_src, n_tgt))
    for i in range(n_src):
        for j in range(n_tgt):
            sim = jaccard_similarity(src_items[i]['choices'], tgt_items[j]['choices'])
            cost_matrix[i, j] = -sim 

    # Solve Assignment Problem
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    total_sim = 0.0
    mapping_dict = {}
    
    for r, c in zip(row_ind, col_ind):
        sim = -cost_matrix[r, c]
        if sim > 0: # Only count meaningful matches
            total_sim += sim
            mapping_dict[src_items[r]['id']] = tgt_items[c]['id']

    # Normalized Score (IoU style)
    match_count = len(mapping_dict)
    effective_union_size = n_src + n_tgt - match_count
    final_score = total_sim / effective_union_size if effective_union_size > 0 else 0.0
        
    return final_score, mapping_dict

# ================= 3. Main Logic =================

def classify_operators(target_op_name: str, model, all_ops_data, struct_thresh, sem_thresh):
    """
    Retrieves and classifies similar operators for the target operator.
    """
    # Find target operator data
    target_idx = next((i for i, op in enumerate(all_ops_data) if op['name'] == target_op_name), -1)
    if target_idx == -1:
        print(f"[Error] Target operator '{target_op_name}' not found in TSL database.")
        return [], []

    target_op_data = all_ops_data[target_idx]
    
    # Pre-compute embeddings
    print("[Info] Encoding operator descriptions...")
    descriptions = [f"Operator: {d['name']}. {d['description']}" for d in all_ops_data]
    embeddings = model.encode(descriptions, convert_to_tensor=True, show_progress_bar=False)
    target_embedding = embeddings[target_idx]
    
    mapping_candidates = []
    llm_candidates = []

    print("[Info] Calculating similarities...")
    for i, current_op in enumerate(all_ops_data):
        if i == target_idx: continue
        
        # Semantic Score (Cosine)
        sem_score = util.cos_sim(target_embedding, embeddings[i]).item()
        
        # Structural Score (KM Algorithm)
        struct_score, align_map = calculate_structural_similarity(target_op_data, current_op)
        
        op_result = {
            'operator': current_op['name'],
            'semantic_score': round(sem_score, 4),
            'structural_score': round(struct_score, 4),
            'alignment_map': align_map
        }
        
        # Classification Logic (As per SpectraDL paper)
        if struct_score >= struct_thresh:
            mapping_candidates.append(op_result)
        elif sem_score >= sem_thresh:
            llm_candidates.append(op_result)

    # Sort results
    mapping_candidates.sort(key=lambda x: x['structural_score'], reverse=True)
    llm_candidates.sort(key=lambda x: x['semantic_score'], reverse=True)
    
    return mapping_candidates, llm_candidates

def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 2: Target Retrieval (Dual Mechanism)")
    
    parser.add_argument('--target_op', type=str, required=True, help='Name of the operator to find targets for (e.g., "acos").')
    parser.add_argument('--tsl_dir', type=str, default='../1_test_specification_extraction/outputs/operator_test_specifications', help='Directory containing TSL files.')
    parser.add_argument('--struct_thresh', type=float, default=0.7, help='Threshold for structural similarity.')
    parser.add_argument('--sem_thresh', type=float, default=0.8, help='Threshold for semantic similarity.')
    
    args = parser.parse_args()
    
    # 1. Load Model
    print("[Info] Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # 2. Load Data
    all_ops = load_all_tsl_data(args.tsl_dir)
    if not all_ops:
        print("[Error] No TSL data loaded. Exiting.")
        return

    # 3. Run Retrieval
    print(f"\n[Task] Finding migration targets for: {args.target_op}")
    map_ops, llm_ops = classify_operators(args.target_op, model, all_ops, args.struct_thresh, args.sem_thresh)
    
    # 4. Print Results
    print("\n" + "="*60)
    print(f"Retrieval Results for '{args.target_op}'")
    print("="*60)
    
    print(f"\n[Group 1: Direct Mapping Candidates] (High Structure Sim >= {args.struct_thresh})")
    if map_ops:
        for op in map_ops[:5]: # Show top 5
            print(f"  - {op['operator']:<20} | Struct: {op['structural_score']} | Sem: {op['semantic_score']}")
    else:
        print("  None found.")

    print(f"\n[Group 2: LLM Synthesis Candidates] (High Semantic Sim >= {args.sem_thresh})")
    if llm_ops:
        for op in llm_ops[:5]: # Show top 5
            print(f"  - {op['operator']:<20} | Sem: {op['semantic_score']} | Struct: {op['structural_score']}")
    else:
        print("  None found.")

if __name__ == '__main__':
    main()