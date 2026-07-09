import os
import json
import argparse
from tqdm import tqdm
from openai import OpenAI

def call_openai_model(client, model, prompt_content):
    """
    Interacts with the OpenAI API to generate the Test Specification Language (TSL).
    """
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "user", "content": prompt_content}
            ],
            model=model,
            temperature=0,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"[Error] API call failed: {e}")
        return None
def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 1: Test Specification Extraction")
    
    # Input and Output Configurations (Relative Paths by default)
    parser.add_argument('--input_file', type=str, 
                        default='aligned_documentation.json', 
                        help='Path to the input JSON file containing aligned documentation.')
    
    parser.add_argument('--output_dir', type=str, 
                        default='operator_test_specifications', 
                        help='Directory where the generated TSL files will be saved.')
    
    parser.add_argument('--prompt_file', type=str, 
                        default='generation_prompt.txt', 
                        help='Path to the text file containing the prompt template.')
    
    # Model Configurations
    parser.add_argument('--model', type=str, 
                        default='o4-mini-2025-04-16', 
                        help='The specific model version to use for generation.')
    
    parser.add_argument('--api_key', type=str, 
                        help='OpenAI API Key. Alternatively, set the OPENAI_API_KEY environment variable.')
    
    parser.add_argument('--base_url', type=str, 
                        default=None,
                        help='Optional OpenAI-compatible API base URL.')
    
    args = parser.parse_args()

    # 1. Initialize API Client
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Error: API Key is missing. Please provide it via --api_key or set the OPENAI_API_KEY environment variable.")
    
    client_kwargs = {"api_key": api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = OpenAI(**client_kwargs)
    
    # 2. Setup Directories and Resources
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"[Info] Created output directory: {args.output_dir}")

    print(f"[Info] Loading prompt template from: {args.prompt_file}")
    if not os.path.exists(args.prompt_file):
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_file} (Please run from the script directory)")
        
    with open(args.prompt_file, 'r', encoding='utf-8') as f:
        prompt_template = f.read()
    
    print(f"[Info] Loading input data from: {args.input_file}")
    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"Input file not found: {args.input_file} (Please run from the script directory)")

    with open(args.input_file, 'r', encoding='utf-8') as f:
        api_data = json.load(f)

    # 3. Main Extraction Loop
    print(f"[Info] Starting extraction using model: {args.model}")
    
    # Handle both list and dictionary structures for robustness
    process_list = api_data if isinstance(api_data, list) else []
    
    for api in tqdm(process_list, desc="Processing Operators"):
        operator_name = api.get('operator_name')
        if not operator_name:
            continue 

        documents = api.get('frameworks', {})
        
        # Prepare the prompt
        doc_str = json.dumps(documents, indent=2)
        full_prompt = prompt_template.replace("{operator_name}", operator_name) \
                                     .replace("{document}", doc_str)
        
        # Generate TSL
        tsl_content = call_openai_model(client, args.model, full_prompt)
        
        if tsl_content:
            # Save the result
            out_filename = f"{operator_name}_TSL.json"
            out_path = os.path.join(args.output_dir, out_filename)
            with open(out_path, 'w', encoding='utf-8') as f:
                f.write(tsl_content)

if __name__ == '__main__':
    main()
