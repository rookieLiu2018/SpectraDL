import os
import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from sentence_transformers import util

def parse_tsl_structured(file_path: str) -> dict:
    """Parses a TSL file into a structured dictionary."""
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

    try:
        for line in lines[:5]:
            if line.lower().startswith('### operator'):
                data['name'] = line.split(':', 1)[1].strip()
            elif line.lower().startswith('### description'):
                data['description'] = line.split(':', 1)[1].strip()
    except Exception:
        pass

    current_section = None
    current_param = None
    active_section_type = None

    for line in lines:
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
                item = line.split('[')[0].strip().rstrip('.')
                if item:
                    current_param.add(item)
    return data

def jaccard_similarity(set1: set, set2: set) -> float:
    if not set1 and not set2: return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

def extract_param_info(op_data: dict) -> list:
    """Flattens parameter structure for alignment."""
    param_info_list = []
    
    for env_name, choices in op_data.get('environments', {}).items():
        if choices:
            param_info_list.append({'id': f"env:{env_name}", 'choices': choices})
            
    params = op_data.get('parameters', {})
    for param_name, attributes in params.items():
        for attr_name, choices in attributes.items():
            if choices:
                param_info_list.append({'id': f"param:{param_name}.{attr_name}", 'choices': choices})
                
    return param_info_list

def calculate_structural_similarity(op1_data: dict, op2_data: dict):
    """Calculates structural similarity using KM algorithm."""
    src_items = extract_param_info(op1_data)
    tgt_items = extract_param_info(op2_data)
    
    n_src, n_tgt = len(src_items), len(tgt_items)
    if n_src == 0 or n_tgt == 0:
        return 0.0, {}

    cost_matrix = np.zeros((n_src, n_tgt))
    for i in range(n_src):
        for j in range(n_tgt):
            sim = jaccard_similarity(src_items[i]['choices'], tgt_items[j]['choices'])
            cost_matrix[i, j] = -sim 

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    total_sim = 0.0
    mapping_dict = {}
    
    for r, c in zip(row_ind, col_ind):
        sim = -cost_matrix[r, c]
        if sim > 0: 
            total_sim += sim
            mapping_dict[src_items[r]['id']] = tgt_items[c]['id']

    match_count = len(mapping_dict)
    effective_union_size = n_src + n_tgt - match_count
    final_score = total_sim / effective_union_size if effective_union_size > 0 else 0.0
        
    return final_score, mapping_dict

def classify_operators_for_migration(
    target_operator_name: str,
    model,      
    all_operators_data: list,        
    threshold_structural: float = 0.5, 
    threshold_semantic: float = 0.6
):
    """
    Classifies operators into structural or semantic candidates for migration.
    """
    target_idx = next((i for i, op in enumerate(all_operators_data) if op['name'] == target_operator_name), -1)
    
    if target_idx == -1:
        print(f"Warning: Target operator '{target_operator_name}' not found.")
        return [], []
        
    target_op_data = all_operators_data[target_idx]

    descriptions = [f"Operator: {d['name']}. {d['description']}" for d in all_operators_data]
    embeddings = model.encode(descriptions, convert_to_tensor=True, show_progress_bar=False)
    target_embedding = embeddings[target_idx]

    mapping_first_ops = []
    llm_first_ops = []
    
    for i, current_op_data in enumerate(all_operators_data):
        if i == target_idx: continue

        semantic_score = util.cos_sim(target_embedding, embeddings[i]).item()
        structural_score, alignment_map = calculate_structural_similarity(target_op_data, current_op_data) 

        op_info = {
            'operator': current_op_data['name'],
            'Semantic Similarity': semantic_score,
            'Structural Similarity': structural_score,
            'Alignment Map': alignment_map
        }
        
        if structural_score >= threshold_structural:
            mapping_first_ops.append(op_info)
        elif semantic_score >= threshold_semantic:
            llm_first_ops.append(op_info)

    mapping_first_ops.sort(key=lambda x: x['Structural Similarity'], reverse=True)
    llm_first_ops.sort(key=lambda x: x['Semantic Similarity'], reverse=True)

    return mapping_first_ops, llm_first_ops