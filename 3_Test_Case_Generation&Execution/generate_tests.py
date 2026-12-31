import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from openai import OpenAI
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectradl.api_mapping import load_api_details, load_api_mapping, normalise_framework_key
from validator import TSLParser, TSLValidator


def build_code_gen_prompt(scf_data: Dict[str, Any], api_name: str, api_details=None) -> str:
    scf_json_str = json.dumps(scf_data, indent=4, ensure_ascii=False)
    details = api_details or {}
    doc = (details.get("doc") or "")[:4000]
    examples = (details.get("examples") or "")[:1500]
    frames = scf_data.get("test_frames", [])
    framework = frames[0].get("Framework", "unknown").lower().strip(".") if frames else "unknown"

    return f"""
You are an expert test automation engineer for deep learning frameworks with a deep understanding of numerical precision and framework-specific testing utilities.
Your goal is to convert a JSON-based Suspicious Composite Frame (SCF) into a simple, high-quality, executable Python test script.

---
INPUT: SUSPICIOUS COMPOSITE FRAME (SCF)
{scf_json_str}

---
FRAMEWORK API REFERENCE
Use this reference for invocation syntax, imports and argument order.
Keep the inputs and oracle specified by the SCF even if the examples differ.
API: {api_name}
{doc}
{examples}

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
   * For `expected_error`, check the expected rejection on each violating frame listed in
     `metadata.target_frame_validation`. Valid frames must still execute successfully.
     Reject unexpected exception types and failures unrelated to the target API.
     Never treat import, setup, or device failures as an expected API rejection.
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


def call_llm_for_code_gen(
    client: OpenAI, model: str, prompt: str, temperature: Optional[float] = 0.3,
) -> Optional[str]:
    try:
        settings = {} if temperature is None else {"temperature": temperature}
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            **settings,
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


def check_scf(data, validator):
    """Reject partial records or stale valid oracles before any model call."""
    oracle = data.get("test_oracle")
    if not isinstance(oracle, dict) or oracle.get("status") not in {"valid", "expected_error"}:
        raise ValueError("Missing or unsupported test oracle")
    checks = [
        validator.validate_frame(frame, strict_schema=True)[0]
        for frame in data["test_frames"]
    ]
    if not all(checks) and oracle["status"] != "expected_error":
        raise ValueError("Frame violates target constraints without an expected-error oracle")
    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Invalid metadata")
    previous = metadata.get("target_frame_validation")
    if previous is not None and [entry["valid"] for entry in previous] != checks:
        raise ValueError("Frame validation differs from the current target TSL")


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
    parser.add_argument(
        "--tsl_dir", type=Path,
        default=REPO_ROOT / "1_test_specification_extraction" / "operator_test_specifications",
        help="Target specifications used when constructing these SCFs.",
    )
    parser.add_argument("--output_dir", type=str, default="./generated_tests")
    parser.add_argument("--api_key", "--openai_key", dest="api_key", help="OpenAI API key.")
    parser.add_argument("--base_url", type=str, default=None, help="Optional OpenAI-compatible base URL.")
    parser.add_argument("--model", type=str, default="o4-mini-2025-04-16")
    parser.add_argument(
        "--temperature", default=0.3, type=lambda s: None if s == "default" else float(s),
        help="Code-generation temperature. Use 'default' to omit the API parameter.",
    )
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

    api_mapping = load_api_details(args.api_doc)
    if not api_mapping:
        return

    all_scf_files = sorted(Path(args.input_scf_dir).rglob("*.json"))
    start = max(0, args.start_index)
    end = start + args.max_files if args.max_files is not None else len(all_scf_files)
    files_to_process = all_scf_files[start:end]
    print(f"[Info] Processing {len(files_to_process)} SCF files (index {start} to {end}).")

    validators = {}
    malformed = unmapped = written = failed = invalid = 0
    for filepath in tqdm(files_to_process, desc="Generating Tests"):
        try:
            scf_data = json.loads(filepath.read_text(encoding="utf-8"))
            op_name = scf_data["operator_name"]
            if not isinstance(op_name, str) or not op_name.strip():
                raise ValueError("Missing operator name")
            frames = scf_data["test_frames"]
            if not isinstance(frames, list) or not frames:
                raise ValueError("Expected a non-empty test_frames list")
            if not all(
                isinstance(f, dict) and isinstance(f.get("Framework"), str) and f["Framework"].strip()
                for f in frames
            ):
                raise ValueError("Missing Framework in one or more test frames")
            framework = frames[0]["Framework"]
            if len({normalise_framework_key(f["Framework"]) for f in frames}) != 1:
                raise ValueError("Mixed frameworks in one SCF")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            malformed += 1
            print(f"[Warning] Skipping {filepath.name}: {exc}. Regenerate the SCF.", file=sys.stderr)
            continue

        fw_key = normalise_framework_key(framework)
        api = api_mapping.get(op_name, {}).get(fw_key)
        if not api:
            unmapped += 1
            print(
                f"[Warning] Skipping {filepath.name}: no API for {op_name!r} "
                f"with Framework={framework!r}. Check the mapping or regenerate the SCF.",
                file=sys.stderr,
            )
            continue

        try:
            if op_name not in validators:
                content = (args.tsl_dir / f"{op_name}_TSL.json").read_text(encoding="utf-8")
                validators[op_name] = TSLValidator(*TSLParser(content).parse())
            check_scf(scf_data, validators[op_name])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            malformed += 1
            print(f"[Warning] Skipping {filepath.name}: {exc}. Regenerate the SCF.", file=sys.stderr)
            continue

        prompt = build_code_gen_prompt(scf_data, api["api_name"], api)
        code = call_llm_for_code_gen(client, args.model, prompt, args.temperature)
        if not code:
            failed += 1
            continue

        # Preserve syntax failures in the generated corpus for validity counts.
        try:
            compile(code, filepath.name, "exec")
        except (SyntaxError, ValueError) as exc:
            invalid += 1
            print(f"[Warning] Invalid Python for {filepath.name}: {exc}", file=sys.stderr)
        fw_out_dir = Path(args.output_dir) / fw_key
        fw_out_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{fw_key}_{safe_filename_part(filepath.stem)}.py"
        out_path = fw_out_dir / out_name
        counter = 1
        while out_path.exists():
            out_path = fw_out_dir / f"{fw_key}_{safe_filename_part(filepath.stem)}_{counter}.py"
            counter += 1
        out_path.write_text(code + "\n", encoding="utf-8")
        written += 1

    print(f"[Info] Wrote {written} tests including {invalid} syntax failures. "
          f"Skipped {malformed} malformed and {unmapped} unmapped SCFs. "
          f"Generation failed for {failed} SCFs.")


if __name__ == "__main__":
    main()
