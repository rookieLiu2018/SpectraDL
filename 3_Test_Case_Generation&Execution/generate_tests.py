import os
import json
import argparse
from typing import Dict, Any, List, Optional
from openai import OpenAI
from tqdm import tqdm

# ==============================================================================
# Helper Function: Load API Mapping
# ==============================================================================
def load_api_mapping(filepath: str) -> Dict[str, Dict[str, str]]:
    """
    Loads API documentation and creates a mapping: {op_name: {framework: api_name}}
    """
    api_mapping = {}
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for operator_info in data:
            op_name = operator_info.get("operator_name")
            if not op_name: continue
            
            framework_details = {}
            for fw_name, fw_data in operator_info.get("frameworks", {}).items():
                # Normalize framework keys (e.g., 'tensorflow' -> 'tf')
                fw_key = fw_name.lower()
                if fw_key == "tensorflow": fw_key = "tf"

                api_name = fw_data.get("api_name")
                if api_name:
                    framework_details[fw_key] = api_name
            
            api_mapping[op_name] = framework_details
            
    except Exception as e:
        print(f"[Fatal Error] Failed to load API mapping from {filepath}: {e}")
        return {}
        
    print(f"[Info] Loaded mapping for {len(api_mapping)} operators.")
    return api_mapping

# ==============================================================================
# Prompt Engineering (PLACEHOLDER)
# ==============================================================================
def build_code_gen_prompt(stf_data: Dict[str, Any], api_name: str) -> str:
    """
    Constructs the LLM prompt. 
    [ACTION REQUIRED]: Paste your specific prompt template here.
    """
    stf_json_str = json.dumps(stf_data, indent=4)
    frames = stf_data.get("test_frames", [])
    framework = frames[0].get("Framework", "unknown").lower().strip('.') if frames else "unknown"

    prompt = f"""
You are an expert test automation engineer for deep learning frameworks with a deep understanding of numerical precision and framework-specific testing utilities.
Your goal is to convert a JSON-based "Suspect Test Frame" (STF) into a simple, high-quality, and executable Python test script.

---
INPUT: SUSPECT TEST FRAME (STF)
{stf_json_str}

---
YOUR TASK:
Generate a complete Python script that performs the following steps:

1.  **Intelligent Imports:**
    * Generate necessary imports for the '{framework}' framework.
    * **Only import `numpy` if it is strictly required** for data creation or for a fallback assertion as described in Step 4.

2.  **Test Data Creation:**
    * Based on the `test_frames`, create the input tensors using the native framework's functions.
    * Pay close attention to "Input dtype" (e.g., 'bfloat16' -> torch.bfloat16) and "Input value" (e.g., 'large magnitude' -> create a tensor with a large number).
    * **Crucially, analyze the `test_oracle`'s `description` and the API for the function `{api_name}`.** If the bug involves special parameters (e.g., an `out=` tensor to store the result), you must create and use this parameter in your code.

3.  **Operator Execution:**
    * Call the precise API: `{api_name}` with the data you created.

4.  **Implement the Test Oracle (VERY IMPORTANT - NEW STRATEGY):**
    * Your goal is to write the **MOST ACCURATE and DTYPE-AWARE** assertion possible.
    * **Deeply analyze the `expected_behavior` and `description`** to understand the core failure principle.
    * Follow this prioritized strategy for choosing an assertion method:

    * **Priority 1: Use Framework-Native Testing Functions (Preferred Method):**
        * **Why:** These are aware of the framework's dtypes (like `bfloat16`, `float16`) and provide the most accurate comparisons.
        * **Examples:**
            * For `torch`: Use `torch.testing.assert_close(...)`. It is the best choice.
            * For `tensorflow`: Use `tf.debugging.assert_near(...)` or `tf.debugging.assert_all_close(...)`.
            * For `mindspore`: Use `mindspore.numpy.allclose(...)` and `assert` that the result is True.
            * For `paddle`: Use `paddle.allclose(...)` and `assert` that the result is True.

    * **Priority 2: Fallback to NumPy Comparison:**
        * **When:** Only use this method if the framework does not provide a suitable native testing function, OR if the `expected_behavior` explicitly requires comparing the result to a `NumPy` reference implementation.
        * **How:** In this case, convert tensors to numpy arrays using `.numpy()` and then use `np.testing.assert_allclose()`.

    * **For "Raise Error" behavior:**
        * Wrap the operator call in a `try...except` block or use a testing framework's specific tool (like `pytest.raises`) to assert that the correct exception is thrown.

5.  **Clarity and Simplicity:**
    * The script must be simple, self-contained, and directly executable.
    * Add `print()` statements to show the inputs and results before the assertion.

---
OUTPUT FORMAT:
Your entire response MUST BE ONLY the raw Python code. Do not include markdown fences, explanations, or any other text.
"""
    return prompt


def call_llm_for_code_gen(client: OpenAI, model: str, prompt: str) -> Optional[str]:
    """Calls the LLM to generate Python code."""
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0.1, 
        )
        content = chat_completion.choices[0].message.content
        
        # Clean Markdown
        if content.startswith("```python"):
            content = content[len("```python"):].strip()
        if content.endswith("```"):
            content = content[:-len("```")].strip()
            
        return content
    except Exception as e:
        print(f"[Error] LLM call failed: {e}")
        return None

# ==============================================================================
# Main Execution Logic
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 4: Test Code Generation")
    
    # Path Arguments (Generic names, no dates)
    parser.add_argument('--input_stf_dir', type=str, required=True, 
                        help='Directory containing Suspect Test Frame (STF) JSON files.')
    parser.add_argument('--api_doc', type=str, required=True, 
                        help='Path to the aligned_documentation.json.')
    parser.add_argument('--output_dir', type=str, default='./generated_tests', 
                        help='Directory to save generated Python scripts.')
    
    # API Configuration
    parser.add_argument('--openai_key', type=str, help='OpenAI API Key')
    parser.add_argument('--model', type=str, default='o4-mini-2025-04-16', help='Model ID')
    
    # Range Control
    parser.add_argument('--start_index', type=int, default=0, help='Start processing from this index.')
    parser.add_argument('--max_files', type=int, default=None, help='Max files to process.')

    args = parser.parse_args()

    # 1. Setup API
    api_key = args.openai_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("API Key missing.")
    client = OpenAI(api_key=api_key, base_url="https://api.openai-proxy.org/v1")

    # 2. Load Mapping
    api_mapping = load_api_mapping(args.api_doc)
    if not api_mapping: return

    # 3. Scan Files
    all_stf_files = []
    for root, _, files in os.walk(args.input_stf_dir):
        for file in files:
            if file.endswith('.json'):
                all_stf_files.append(os.path.join(root, file))

    # 4. Range Slicing
    total_files = len(all_stf_files)
    start = max(0, args.start_index)
    end = start + args.max_files if args.max_files is not None else total_files
    files_to_process = all_stf_files[start:end]
    
    print(f"[Info] Processing {len(files_to_process)} files (Index {start} to {end}).")

    # 5. Main Loop
    for i, filepath in enumerate(tqdm(files_to_process, desc="Generating Tests")):
        filename = os.path.basename(filepath)
        
        try:
            # Parse Metadata: Expecting format like "issueID-op-framework.json"
            clean_name = filename.replace('.json', '')
            parts = [p for p in clean_name.split('-') if p]
            
            # Smart parsing logic
            if clean_name.startswith('MIGRATED'):
                # Format: MIGRATED-issueID-opName-fw
                if len(parts) >= 4:
                    issue_id = parts[1]
                    op_name = parts[2]
                    framework = parts[3]
                else:
                    raise ValueError("Invalid MIGRATED filename format")
            else:
                # Format: issueID-opName-fw (or similar variants)
                if len(parts) >= 3:
                    issue_id = parts[0]
                    op_name = parts[1]
                    framework = parts[-1] 
                else:
                    # Fallback: try to read from JSON if filename is too short
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        op_name = data.get('operator_name', 'unknown')
                        frames = data.get('test_frames', [{}])
                        framework = frames[0].get('Framework', 'unknown')
                        issue_id = "unknown"

        except Exception:
            # print(f" [Skip] Cannot parse metadata for {filename}")
            continue

        # Prepare Framework Key
        fw_key = framework.lower().strip('.')
        if fw_key == 'tensorflow': fw_key = 'tf'
        if fw_key == 'pytorch': fw_key = 'torch'
        
        # Get API Name
        api_name = api_mapping.get(op_name, {}).get(fw_key)
        if not api_name: continue

        # Load & Generate
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                stf_data = json.load(f)
        except:
            continue

        prompt = build_code_gen_prompt(stf_data, api_name)
        code = call_llm_for_code_gen(client, args.model, prompt)
        
        if code:
            # Output Directory: ./generated_tests/tf/
            fw_out_dir = os.path.join(args.output_dir, fw_key)
            os.makedirs(fw_out_dir, exist_ok=True)
            
            out_name = f"{fw_key}_{issue_id}.py"
            out_path = os.path.join(fw_out_dir, out_name)

            counter = 1
            while os.path.exists(out_path):
                out_name = f"{fw_key}_{issue_id}_{counter}.py"
                out_path = os.path.join(fw_out_dir, out_name)
                counter += 1

            with open(out_path, 'w', encoding='utf-8') as f:
                f.write(code)

if __name__ == "__main__":
    main()