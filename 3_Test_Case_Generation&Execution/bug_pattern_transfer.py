import os
import json
import copy
import re
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict
from openai import OpenAI
from sentence_transformers import SentenceTransformer

try:
    from similary import classify_operators_for_migration, parse_tsl_structured, calculate_structural_similarity
except ImportError:
    print("[Error] similary.py not found. Please ensure it is in the same directory.")
    exit(1)

# ==============================================================================
# Import TSL Validator (Fallback mechanism)
# ==============================================================================
try:
    from validator import TSLParser, TSLValidator
except ImportError:
    print("[Warning] validator.py not found. Using simple fallback validation.")
    class TSLParser:
        def __init__(self, content): pass
        def parse(self): return [], []
    class TSLValidator:
        def __init__(self, cats, props): pass
        def validate_frame(self, frame): return True, ""

# ==============================================================================
# Core Data Structures
# ==============================================================================
@dataclass
class TestOracle:
    description: str
    expected_behavior: str
    status: str = "Valid"
    violation_info: str = ""

@dataclass
class ErrorKnowledgeUnit:
    operator_name: str
    test_frames: List[Dict[str, Any]]
    test_oracle: TestOracle

# ==============================================================================
# Migration Manager
# ==============================================================================
class MigrationManager:
    def __init__(self, target_tsl_content: str):
        if 'TSLParser' in globals():
            try:
                self.parser = TSLParser(target_tsl_content)
                self.categories, self.properties = self.parser.parse()
                self.validator = TSLValidator(self.categories, self.properties)
                self.cat_map = {cat.name: {c.name: c for c in cat.choices} for cat in self.categories}
            except:
                self.cat_map = {} 
        else:
            self.cat_map = {}

    def _project_value(self, src_val: str, tgt_cat_name: str) -> Optional[str]:
        if tgt_cat_name not in self.cat_map: return src_val 
        tgt_choices = list(self.cat_map[tgt_cat_name].keys())
        norm_src = str(src_val).strip().rstrip('.').lower()
        
        for cand in tgt_choices:
            if str(cand).strip().rstrip('.').lower() == norm_src: return cand
        for cand in tgt_choices:
            if norm_src in str(cand).lower() or str(cand).lower() in norm_src: return cand
        return tgt_choices[0] if tgt_choices else None

    def construct_PSCF_structural(self, src_frame: Dict[str, str], alignment_map: Dict[str, str]) -> Dict[str, str]:
        pscf = {}
        for map_src_id, map_tgt_id in alignment_map.items():
            try:
                src_cat = map_src_id.split(':')[1].split('.')[0] 
                tgt_cat = map_tgt_id.split(':')[1].split('.')[0]
            except: continue

            src_val = None
            for k, v in src_frame.items():
                if k.lower() in src_cat.lower() or src_cat.lower() in k.lower():
                    src_val = v
                    break
            
            if src_val:
                tgt_val = self._project_value(src_val, tgt_cat)
                if tgt_val: pscf[tgt_cat] = tgt_val
        return pscf

    def adapt_oracle(self, frame: Dict, source_oracle: TestOracle) -> Tuple[bool, TestOracle]:
        is_valid = True
        msg = ""
        if hasattr(self, 'validator'):
            is_valid, msg = self.validator.validate_frame(frame)
        else:
            msg = "Validation skipped (module missing)"
            
        new_oracle = copy.deepcopy(source_oracle)
        if is_valid:
            new_oracle.status = "Valid"
            new_oracle.description = f"[Inherited] {source_oracle.description}"
        else:
            new_oracle.status = "Invalid"
            new_oracle.expected_behavior = "Expect Error"
            new_oracle.violation_info = msg
        return is_valid, new_oracle

# ==============================================================================
# Generalization Logic
# ==============================================================================

def generalize_structurally(source_eku: ErrorKnowledgeUnit, target_op_name: str, tsl_dir: str, alignment_map: Dict) -> Optional[ErrorKnowledgeUnit]:
    tgt_path = os.path.join(tsl_dir, f"{target_op_name}_TSL.json")
    if not os.path.exists(tgt_path): return None
    
    with open(tgt_path, 'r', encoding='utf-8') as f: tgt_content = f.read()
    manager = MigrationManager(tgt_content)
    
    new_frames = []
    final_oracle = None
    
    for src_frame in source_eku.test_frames:
        pscf = manager.construct_PSCF_structural(src_frame, alignment_map)
        if not pscf: continue 
        
        _, adapted_oracle = manager.adapt_oracle(pscf, source_eku.test_oracle)
        new_frames.append(pscf)
        if final_oracle is None: final_oracle = adapted_oracle

    if not new_frames: return None

    return ErrorKnowledgeUnit(
        operator_name=target_op_name,
        test_frames=new_frames,
        test_oracle=final_oracle
    )

def generalize_semantically_llm(source_eku: ErrorKnowledgeUnit, target_op_name: str, tsl_dir: str, api_key: str, model: str) -> Optional[ErrorKnowledgeUnit]:
    print(f"    [LLM-TASK] Starting task for target '{target_op_name}'")

    tgt_path = os.path.join(tsl_dir, f"{target_op_name}_TSL.json")
    if not os.path.exists(tgt_path):
        print(f"    [!] Error: TSL file for '{target_op_name}' not found.")
        return None
    with open(tgt_path, 'r', encoding='utf-8') as f: target_tsl_content = f.read()

    # 1. Prepare JSON string for the prompt
    source_eku_json_str = json.dumps(asdict(source_eku), indent=4)
    
    # 2. YOUR ORIGINAL PROMPT
    prompt = f"""
You are a senior software test engineer with a talent for identifying the root cause of bugs and generalizing them into new test cases.

Your goal is to analyze the root cause of a bug in a 'source' operator and creatively apply that same bug pattern to a 'target' operator to generate a new, potentially error-inducing test case (a "suspect frame").

--------------------
INPUT 1: THE ORIGINAL BUG REPORT (SOURCE EKU FOR {source_eku.operator_name})
The JSON below describes a bug, including the conditions that trigger it (`test_frames`) and a description of the failure (`test_oracle`).
{source_eku_json_str}

--------------------
INPUT 2: THE NEW OPERATOR'S RULES (TARGET TSL FOR {target_op_name})
This is the rulebook for the new operator you are targeting. The test frame you generate MUST be valid according to these rules.

<TARGET_TSL_TEXT>
{target_tsl_content}
</TARGET_TSL_TEXT>

YOUR TASK:

1.  **Understand the Bug Pattern:** Analyze the `SOURCE_EKU_JSON`. Identify the core conditions that trigger the bug.

2.  **Generate a Suspect Frame based on the `TARGET_TSL_TEXT`:**
    * Apply the bug pattern you identified to the target operator.

    * **--- CRITICAL RULE 1: COMPLETENESS ---**
    * Each generated `test_frame` object MUST be complete. This means EVERY Category defined in the `TARGET_TSL_TEXT` MUST exist as a key in the dictionary. If a Category is not mentioned in the source bug report, you MUST select a reasonable default choice for it from the TSL. DO NOT omit any categories.

    * **--- CRITICAL RULE 2: FRAME STRUCTURE ---**
    * If the source `test_frames` list contains multiple objects to compare scenarios (e.g., CPU vs. GPU), your generated list MUST also contain the same number of objects to replicate that exact comparison structure.

    * **--- CRITICAL RULE 3: KEYS MUST BE EXACT ---**
    * The **keys** of the dictionary MUST be an EXACT, case-sensitive match to the Category names found in the TSL.

    * **--- CRITICAL RULE 4: VALUES MUST BE VERBATIM COPIES ---**
    * The **value** for each key MUST be a **VERBATIM, CHARACTER-FOR-CHARACTER** copy of one of the choices listed under that Category in the `TARGET_TSL_TEXT`.
    * **DO NOT MODIFY OR REFORMAT THE CHOICE IN ANY WAY.** For example:
        * If the TSL lists the choice as `"2"`, your value MUST be `"2"`, **NOT** `"2.0"`.
        * If the TSL lists the choice as `"inf."`, your value MUST be `"inf."`, **NOT** `"Infinity"`.
    * **DO NOT INVENT a new choice.** If the code uses a scalar, find the TSL choice like `"empty."`. DO NOT use `"scalar."`.
    * **DO NOT ADD DESCRIPTIONS to the choice value.** The value must match the TSL choice exactly, like `"finite complex numbers."`.

OUTPUT FORMAT:
Your entire response must be a single test_frames.When producing output, don’t wrap the entire output in parentheses, and use double quotes in JSON, for example:

       {{
            "Framework": "tensorflow.",
            "Device": "CPU.",
            "Input dtype": "complex64.",
            "Input shape": "empty.",
            "Input value": "finite complex numbers."
       }},
       {{
            "Framework": "tensorflow.",
            "Device": "GPU.",
            "Input dtype": "complex64.",
            "Input shape": "empty.",
            "Input value": "finite complex numbers."
       }}
"""

    # 3. Call LLM
    try:
        client = OpenAI(api_key=api_key, base_url="https://api.openai-proxy.org/v1")
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt, "temperature": 0}],
            model=model, 
        )
        content = chat_completion.choices[0].message.content
        
        # 4. Clean & Parse JSON
        content = re.sub(r'^```json\s*|\s*```$', '', content.strip(), flags=re.MULTILINE)
        if content.startswith('{'): content = f"[{content}]" 
        
        parsed_frames = json.loads(content)
        
        if not isinstance(parsed_frames, list): return None

        manager = MigrationManager(target_tsl_content)
        valid_frames = []
        final_oracle = source_eku.test_oracle
        
        for frame in parsed_frames:
            is_valid, _ = manager.adapt_oracle(frame, source_eku.test_oracle)
            if is_valid: valid_frames.append(frame)
        
        if not valid_frames: return None

        return ErrorKnowledgeUnit(
            operator_name=target_op_name,
            test_frames=valid_frames,
            test_oracle=final_oracle
        )
    except Exception as e:
        print(f"    [Error] LLM semantic transfer failed: {e}")
        return None

# ==============================================================================
# Helper to load all TSLs for retrieval
# ==============================================================================
def load_tsl_database(tsl_dir: str) -> List[Dict]:
    if not os.path.exists(tsl_dir): return []
    files = [os.path.join(tsl_dir, f) for f in os.listdir(tsl_dir) if f.endswith('.json')]
    db = []
    for fpath in files:
        try:
            op_data = parse_tsl_structured(fpath)
            if op_data.get('name', 'unknown') != 'unknown':
                db.append(op_data)
        except: pass
    return db

# ==============================================================================
# Main Execution
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 3: Bug Pattern Transfer")
    
    # Inputs
    parser.add_argument('--source_issue', type=str, required=True, 
                        help='Path to the bug pattern json file.')
    
    parser.add_argument('--tsl_dir', type=str, 
                        default='../1_test_specification_extraction/operator_test_specifications',
                        help='Directory containing TSL files.')
    
    parser.add_argument('--output_dir', type=str, default='stf_outputs')
    parser.add_argument('--openai_key', type=str, help='OpenAI API Key')
    
    # Retrieval Config
    parser.add_argument('--struct_thresh', type=float, default=0.7)
    parser.add_argument('--sem_thresh', type=float, default=0.8)

    args = parser.parse_args()

    if not os.path.exists(args.source_issue):
        raise FileNotFoundError(f"Source issue not found: {args.source_issue}")

    # 1. Load Source Bug
    with open(args.source_issue, 'r', encoding='utf-8') as f:
        data = json.load(f)
    source_eku = ErrorKnowledgeUnit(
        operator_name=data.get("operator name"),
        test_frames=data.get("test_frames"),
        test_oracle=TestOracle(**data.get("test_oracle"))
    )
    issue_id = os.path.basename(args.source_issue).split('_')[0]

    # 2. Dynamic Retrieval (On-the-fly)
    print(f"[Info] Retrieving targets for: {source_eku.operator_name}...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    all_operators_data = load_tsl_database(args.tsl_dir)
    
    if not all_operators_data:
        print("[Error] TSL database is empty. Cannot perform retrieval.")
        return

    struct_ops, sem_ops = classify_operators_for_migration(
        target_operator_name=source_eku.operator_name,
        model=model,
        all_operators_data=all_operators_data,
        threshold_structural=args.struct_thresh,
        threshold_semantic=args.sem_thresh
    )
    
    print(f"[Info] Found: {len(struct_ops)} Struct, {len(sem_ops)} Sem candidates.")
    if not os.path.exists(args.output_dir): os.makedirs(args.output_dir)

    # 3. Structural Transfer
    for op_info in struct_ops:
        target_op = op_info['operator']
        alignment_map = op_info['Alignment Map']
        print(f" -> Structural Transfer to {target_op}...")
        res_eku = generalize_structurally(source_eku, target_op, args.tsl_dir, alignment_map)
        if res_eku:
            out_path = os.path.join(args.output_dir, f"{issue_id}_STRUCT_{target_op}.json")
            with open(out_path, 'w', encoding='utf-8') as f: json.dump(asdict(res_eku), f, indent=2)

    # 4. Semantic Transfer
    if args.openai_key:
        for op_info in sem_ops: 
            target_op = op_info['operator']
            print(f" -> Semantic Transfer to {target_op}...")
            res_eku = generalize_semantically_llm(
                source_eku, target_op, args.tsl_dir, args.openai_key, "o4-mini-2025-04-16"
            )
            if res_eku:
                out_path = os.path.join(args.output_dir, f"{issue_id}_SEM_{target_op}.json")
                with open(out_path, 'w', encoding='utf-8') as f: json.dump(asdict(res_eku), f, indent=2)

if __name__ == '__main__':
    main()