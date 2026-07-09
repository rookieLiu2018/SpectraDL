import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from openai import OpenAI
from tqdm import tqdm


def load_api_mapping(filepath: str) -> Dict[str, Dict[str, str]]:
    """Load aligned documentation as {operator: {framework: api_name}}."""
    api_mapping = {}
    try:
        data = json.loads(Path(filepath).read_text(encoding="utf-8"))
        for operator_info in data:
            op_name = operator_info.get("operator_name")
            if not op_name:
                continue

            framework_details = {}
            for fw_name, fw_data in operator_info.get("frameworks", {}).items():
                fw_key = fw_name.lower()
                if fw_key == "tensorflow":
                    fw_key = "tf"
                api_name = fw_data.get("api_name") if fw_data else None
                if api_name:
                    framework_details[fw_key] = api_name
            api_mapping[op_name] = framework_details
    except Exception as exc:
        print(f"[Fatal Error] Failed to load API mapping from {filepath}: {exc}")
        return {}

    print(f"[Info] Loaded mapping for {len(api_mapping)} operators.")
    return api_mapping


def build_code_gen_prompt(scf_data: Dict[str, Any], api_name: str) -> str:
    scf_json_str = json.dumps(scf_data, indent=4)
    frames = scf_data.get("test_frames", [])
    framework = frames[0].get("Framework", "unknown").lower().strip(".") if frames else "unknown"

    return f"""
You are an expert test automation engineer for deep learning frameworks with a deep understanding of numerical precision and framework-specific testing utilities.
Your goal is to convert a JSON-based Suspicious Composite Frame (SCF) into a simple, high-quality, executable Python test script.

---
INPUT: SUSPICIOUS COMPOSITE FRAME (SCF)
{scf_json_str}

---
YOUR TASK:
Generate a complete Python script that performs the following steps:

1. Intelligent imports:
   * Generate necessary imports for the '{framework}' framework.
   * Only import numpy if it is needed for data creation or for a reference assertion.

2. Test data creation:
   * Create input tensors from the SCF `test_frames` using native framework APIs.
   * Preserve dtype, shape, value, device, and other TSL category choices encoded in the SCF.
   * If the SCF oracle mentions special parameters such as `out=`, create and use them.

3. Operator execution:
   * Call the precise target API: `{api_name}`.

4. Oracle implementation:
   * If `test_oracle.status` is `expected_error`, assert that the target API raises a controlled exception.
   * Otherwise, implement the most dtype-aware assertion possible.
   * Prefer native framework testing helpers: `torch.testing.assert_close`, `tf.debugging.assert_near`, `paddle.allclose`, or `mindspore.numpy.allclose`.
   * Use NumPy only when the oracle explicitly requires a NumPy reference or the framework lacks a native comparison helper.

5. Clarity:
   * The script must be self-contained and directly executable.
   * Print the created inputs and observed outputs before assertions.

---
OUTPUT FORMAT:
Return only raw Python code. Do not include markdown fences, explanations, or comments outside the code.
"""


def call_llm_for_code_gen(client: OpenAI, model: str, prompt: str) -> Optional[str]:
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0.1,
        )
        content = chat_completion.choices[0].message.content.strip()
        if content.startswith("```python"):
            content = content[len("```python") :].strip()
        if content.endswith("```"):
            content = content[: -len("```")].strip()
        return content
    except Exception as exc:
        print(f"[Error] LLM call failed: {exc}")
        return None


def normalise_framework_key(framework: str) -> str:
    fw_key = framework.lower().strip(".")
    if fw_key == "tensorflow":
        return "tf"
    if fw_key == "pytorch":
        return "torch"
    return fw_key


def safe_filename_part(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "unknown"


def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 3: SCF-to-Test Generation")
    parser.add_argument(
        "--input_scf_dir",
        "--input_stf_dir",
        dest="input_scf_dir",
        required=True,
        help="Directory containing SCF JSON files. --input_stf_dir is kept for backward compatibility.",
    )
    parser.add_argument("--api_doc", type=str, required=True, help="Path to aligned_documentation.json.")
    parser.add_argument("--output_dir", type=str, default="./generated_tests")
    parser.add_argument("--api_key", "--openai_key", dest="api_key", help="OpenAI API key.")
    parser.add_argument("--base_url", type=str, default=None, help="Optional OpenAI-compatible base URL.")
    parser.add_argument("--model", type=str, default="o4-mini-2025-04-16")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--max_files", type=int, default=None)
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("API key missing. Provide --api_key or set OPENAI_API_KEY.")

    client_kwargs = {"api_key": api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = OpenAI(**client_kwargs)

    api_mapping = load_api_mapping(args.api_doc)
    if not api_mapping:
        return

    all_scf_files = sorted(Path(args.input_scf_dir).rglob("*.json"))
    start = max(0, args.start_index)
    end = start + args.max_files if args.max_files is not None else len(all_scf_files)
    files_to_process = all_scf_files[start:end]
    print(f"[Info] Processing {len(files_to_process)} SCF files (index {start} to {end}).")

    for filepath in tqdm(files_to_process, desc="Generating Tests"):
        try:
            scf_data = json.loads(filepath.read_text(encoding="utf-8"))
        except Exception:
            continue

        op_name = scf_data.get("operator_name", "unknown")
        frames = scf_data.get("test_frames", [{}])
        framework = frames[0].get("Framework", "unknown") if frames else "unknown"
        fw_key = normalise_framework_key(framework)
        api_name = api_mapping.get(op_name, {}).get(fw_key)
        if not api_name:
            continue

        prompt = build_code_gen_prompt(scf_data, api_name)
        code = call_llm_for_code_gen(client, args.model, prompt)
        if not code:
            continue

        fw_out_dir = Path(args.output_dir) / fw_key
        fw_out_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{fw_key}_{safe_filename_part(filepath.stem)}.py"
        out_path = fw_out_dir / out_name
        counter = 1
        while out_path.exists():
            out_path = fw_out_dir / f"{fw_key}_{safe_filename_part(filepath.stem)}_{counter}.py"
            counter += 1
        out_path.write_text(code + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
