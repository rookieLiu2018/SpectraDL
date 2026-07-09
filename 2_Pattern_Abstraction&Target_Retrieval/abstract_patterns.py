import os
import json
import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectradl.schemas import FaultCompositeFrame

@dataclass
class Issue:
    url: str
    title: str
    description: str
    code_snippets: str
    involved_apis: List[str]

def load_issues_from_file(filepath: str) -> List[Issue]:
    """
    Loads issues from a JSON file. Robustly handles the "Involved APIs" field.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Issues file not found: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    issues_list: List[Issue] = []
    
    for issue_data in data:
        # Robust handling for 'Involved APIs'
        apis_raw = issue_data.get("Involved APIs")
        apis = []
        
        if isinstance(apis_raw, str):
            # Split by comma and remove empty strings
            apis = [api.strip() for api in apis_raw.split(',') if api.strip()]
        elif isinstance(apis_raw, list):
            # Ensure all elements are strings
            apis = [str(api).strip() for api in apis_raw if str(api).strip()]
        
        # Create Issue object
        issue_obj = Issue(
            url=issue_data.get("URL", ""),
            title=issue_data.get("Title", ""),
            description=issue_data.get("Description", ""),
            code_snippets=issue_data.get("Code Snippets", ""),
            involved_apis=apis
        )
        issues_list.append(issue_obj)
        
    return issues_list

def load_tsl_content(api_name: str, tsl_directory: str) -> str:
    """
    Loads the TSL content for a specific API.
    Assumes the filename format: '{api_name}_TSL.json'.
    """
    filename = f"{api_name}_TSL.json"
    filepath = os.path.join(tsl_directory, filename)
    
    if not os.path.exists(filepath):
        # Tip: Ensure Phase 1 output filenames match this pattern
        raise FileNotFoundError(f"TSL file not found for API '{api_name}' at {filepath}")
        
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()

def extract_json_from_response(response_text: str) -> Optional[dict]:
    """
    Robustly extracts JSON from LLM response, handling markdown blocks or extra text.
    """
    try:
        # 1. Try direct parsing
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    # 2. Try to strip markdown code blocks (Common with o4-mini)
    try:
        clean_text = re.sub(r'^```json\s*', '', response_text, flags=re.MULTILINE)
        clean_text = re.sub(r'\s*```$', '', clean_text, flags=re.MULTILINE)
        return json.loads(clean_text)
    except json.JSONDecodeError:
        pass
        
    # 3. Try to find the first '{' and last '}'
    try:
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1
        if json_start != -1 and json_end != -1:
            json_str = response_text[json_start:json_end]
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    return None

def build_abstraction_prompt(issue: Issue, api_name: str, tsl_content: str) -> str:
    """
    Constructs the prompt for extracting the paper-level Fault Composite Frame (FCF).
    """
    prompt = f"""
    You are an expert software test engineer and static code analysis specialist. Your task is to accurately extract a structured "test frame" based on a set of Test Specification Language (TSL) rules and a code snippet that causes an error.

    **Input 1: Test Specification Language (TSL) for `{api_name}`**
    ```text
    {tsl_content}
    ```

    **Input 2: Error-inducing Code Snippet and Full Issue Description**
    ```python
    {issue.code_snippets}
    ```
    ```text
    {issue.description}
    ```

    **Your Task:**
    Your goal is to generate a single Fault Composite Frame (FCF) JSON object containing three main keys: "operator_name", "test_frames", and "test_oracle".

    1.  **For "test_frames"**:
        * Analyze the code snippet for relevant API calls that match the TSL.
        * Create a list of test frame objects. If the code shows a comparison (e.g., float32 vs float64), create two objects; otherwise, create one.
        * Each test frame object is a dictionary of parameters mapped from the code, both 'Environments' and 'Parameters'.
        * **The *keys* of the dictionary MUST be an exact, case-sensitive match to the Category names found in the TSL (e.g., if the TSL has `Framework:`, the key in the JSON must be `"Framework"`).**
        * **The *value* for each parameter in the dictionary MUST be one of the exact strings listed as a choice for that Category in the TSL. Do not invent, infer, or modify values.**

    2.  **For "test_oracle"**:
        * Create an object with two keys: "description" and "expected_behavior".
        * **--- CRITICAL ORACLE RULE: PORTABILITY ---**
        * **Both `description` and `expected_behavior` MUST be written in a generic and portable way. AVOID using the specific operator name (e.g., `{issue.involved_apis[0]}`). Instead, refer to the operator by its mathematical or functional category.**

         * **description:**
            * **Task:** Synthesize a precise, factual summary of the bug's trigger conditions based *only* on the 'Issue Description' and 'Code Snippets'.
            * **Constraint 1:** Focus on the specific circumstances that cause the error: tensor dtypes (e.g., complex64), shapes, specific input values (e.g., large-magnitude numbers), and hardware (e.g., CPU vs. GPU).
            * **Constraint 2 (VERY IMPORTANT):** Do NOT abstract or categorize the operator. Avoid phrases like "inverse trigonometric function" or "element-wise operation". Refer to the function neutrally as "**the operation**" or "**the function**". The goal is to describe the *context* of the bug, not the operator's mathematical purpose.

        * **expected_behavior:**
            * **Task:** Define the single, most fundamental rule that was violated. The rule should be extremely simple, abstract, and portable.
            * **Constraint:** This rule MUST NOT mention the specific operator name.
            * **Good Examples (Keep it this simple and direct):**
                * "The operation's output on CPU and GPU should be consistent for the same input."
                * "The operation should produce numerically correct results for large input values."
                * "The operation's output for a given dtype should match the results of a trusted reference implementation."

    Good examples of such principles:
    - "Binary element-wise arithmetic operations should produce consistent results across different hardware devices (CPU vs. GPU) for the same inputs."
    - "Reduction operations on low-precision floating-point numbers (e.g., float16) should maintain numerical stability and avoid unnecessary overflows."
    - "Mathematical functions should adhere to their defined domain and range, correctly handling inputs at boundary values."

    **Strictly output the final JSON object in the following format. Do not include any additional explanations or comments.**

    {{"operator_name": "{api_name}",
      "test_frames": [
        {{
          "Framework": "choice_value_1",
          "Device": "choice_value_2"
        }}
      ],
      "test_oracle": {{
        "description": "A detailed and comprehensive summary of the bug's trigger conditions, written in a generic way.",
        "expected_behavior": "An abstract, portable rule for the correct behavior."
      }}
    }}
    """
    return prompt

def get_llm_response(client: OpenAI, model: str, prompt: str) -> Optional[str]:
    """
    Sends the prompt to OpenAI and retrieves the response.
    """
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "user", "content": prompt}
            ],
            model=model,
            temperature=0,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        print(f"[Error] OpenAI API call failed: {e}")
        return None

# ================= 3. Main Execution =================
def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 2: Bug Pattern Abstraction")

    # Path Arguments (Adjusted to your relative directory structure)
    parser.add_argument(
        '--issues_file', type=str,
        default='historical_issues.json',  # Looks in current dir
        help='Path to the filtered historical issues JSON file.'
    )

    parser.add_argument(
        '--tsl_dir', type=str,
        default='../1_test_specification_extraction/operator_test_specifications', # Looks in Phase 1 output
        help='Directory containing TSL files generated in Phase 1.'
    )

    parser.add_argument(
        '--output_dir', type=str,
        default='bug_patterns', # Output to current dir
        help='Directory to save the abstracted bug patterns.'
    )

    # Model Configuration
    parser.add_argument('--model', type=str, default='o4-mini-2025-04-16', help='OpenAI Model ID')
    parser.add_argument('--api_key', type=str, help='OpenAI API Key')
    parser.add_argument('--base_url', type=str, default=None, help='Optional OpenAI-compatible base URL')

    args = parser.parse_args()

    # 1. Setup API Client
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("API Key missing. Set OPENAI_API_KEY env var or pass --api_key.")

    client_kwargs = {"api_key": api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = OpenAI(**client_kwargs)

    # 2. Setup Directories
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"[Info] Created output directory: {args.output_dir}")

    # 3. Load Issues
    print(f"[Info] Loading issues from: {args.issues_file}")
    try:
        all_issues = load_issues_from_file(args.issues_file)
        print(f"[Info] Successfully loaded {len(all_issues)} issues.")
    except Exception as e:
        print(f"[Error] Failed to load issues file: {e}")
        return

    # 4. Main Loop
    print(f"[Info] Starting abstraction using model: {args.model}")
    print("-" * 40)

    for i, issue in enumerate(tqdm(all_issues, desc="Processing Issues")):
        if not issue.involved_apis:
            continue

        for api_name in issue.involved_apis:
            # Clean API name (remove parentheses/namespaces if complex)
            clean_api = api_name.split('(')[0].strip().split('.')[-1]

            try:
                # A. Load TSL
                tsl_content = load_tsl_content(clean_api, args.tsl_dir)
                
                if not tsl_content:
                    # Optional: Print warning or skip silently
                    # print(f"  [Skip] No TSL found for {clean_api}")
                    continue

                # B. Build Prompt
                prompt = build_abstraction_prompt(issue, clean_api, tsl_content)

                # C. Call LLM
                response = get_llm_response(client, args.model, prompt)

                if response:
                    # D. Save Result
                    # Generate a safe filename using URL ID or index
                    issue_id = issue.url.strip().split('/')[-1] if issue.url else f"id_{i}"
                    filename = f"pattern_{issue_id}_{clean_api}.json"
                    filepath = os.path.join(args.output_dir, filename)

                    with open(filepath, 'w', encoding='utf-8') as f:
                        # Try to parse as JSON to prettify, else write raw string
                        try:
                            # Clean code blocks (```json ... ```) if LLM outputs them
                            cleaned_resp = re.sub(
                                r'^```json\s*|\s*```$', '',
                                response.strip(),
                                flags=re.MULTILINE
                            )
                            parsed_json = json.loads(cleaned_resp)
                            fcf = FaultCompositeFrame.from_dict(
                                parsed_json,
                                source_issue=issue.url,
                            )
                            json.dump(fcf.to_dict(), f, indent=2, ensure_ascii=False)
                        except json.JSONDecodeError:
                            f.write(cleaned_resp)
                        
            except Exception as e:
                print(f" [Error] Processing {clean_api} in issue {i}: {e}")

if __name__ == '__main__':
    main()
