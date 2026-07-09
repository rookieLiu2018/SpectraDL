import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectradl.retrieval import classify_operators_for_migration, load_tsl_database
from spectradl.schemas import FaultCompositeFrame, SuspiciousCompositeFrame, TestOracle

try:
    from validator import TSLParser, TSLValidator
except ImportError:
    print("[Warning] validator.py not found. Using fallback validation.")

    class TSLParser:
        def __init__(self, content):
            self.content = content

        def parse(self):
            return [], []

    class TSLValidator:
        def __init__(self, categories, properties):
            self.categories = categories
            self.properties = properties

        def validate_frame(self, frame):
            return True, "Validation skipped because validator.py is unavailable."


class MigrationManager:
    def __init__(self, target_tsl_content: str):
        try:
            self.parser = TSLParser(target_tsl_content)
            self.categories, self.properties = self.parser.parse()
            self.validator = TSLValidator(self.categories, self.properties)
            self.cat_map = {cat.name: {choice.name: choice for choice in cat.choices} for cat in self.categories}
        except Exception:
            self.categories = []
            self.properties = {}
            self.validator = None
            self.cat_map = {}

    def _project_value(self, src_val: str, tgt_cat_name: str) -> Optional[str]:
        if tgt_cat_name not in self.cat_map:
            return src_val

        tgt_choices = list(self.cat_map[tgt_cat_name].keys())
        norm_src = str(src_val).strip().rstrip(".").lower()

        for candidate in tgt_choices:
            if str(candidate).strip().rstrip(".").lower() == norm_src:
                return candidate
        for candidate in tgt_choices:
            norm_candidate = str(candidate).lower()
            if norm_src in norm_candidate or norm_candidate in norm_src:
                return candidate
        return tgt_choices[0] if tgt_choices else None

    def construct_scf_structural(self, src_frame: Dict[str, str], alignment_map: Dict[str, str]) -> Dict[str, str]:
        scf_frame = {}
        for map_src_id, map_tgt_id in alignment_map.items():
            try:
                src_cat = map_src_id.split(":", 1)[1].split(".", 1)[0]
                tgt_cat = map_tgt_id.split(":", 1)[1].split(".", 1)[0]
            except IndexError:
                continue

            src_val = None
            for key, value in src_frame.items():
                if key.lower() in src_cat.lower() or src_cat.lower() in key.lower():
                    src_val = value
                    break

            if src_val:
                tgt_val = self._project_value(src_val, tgt_cat)
                if tgt_val:
                    scf_frame[tgt_cat] = tgt_val
        return scf_frame

    def adapt_oracle(self, frame: Dict[str, Any], source_oracle: TestOracle) -> Tuple[bool, TestOracle]:
        if self.validator:
            is_valid, message = self.validator.validate_frame(frame)
        else:
            is_valid, message = True, "Validation skipped."

        if is_valid:
            oracle = copy.deepcopy(source_oracle)
            oracle.status = "valid"
            oracle.description = f"[Inherited] {source_oracle.description}"
            return True, oracle

        return False, TestOracle.expected_error(message)


def generalize_structurally(
    source_fcf: FaultCompositeFrame,
    target_op_name: str,
    tsl_dir: str,
    alignment_map: Dict[str, str],
    retrieval_scores: Optional[Dict[str, float]] = None,
) -> Optional[SuspiciousCompositeFrame]:
    target_tsl_path = Path(tsl_dir) / f"{target_op_name}_TSL.json"
    if not target_tsl_path.exists():
        return None

    manager = MigrationManager(target_tsl_path.read_text(encoding="utf-8"))
    new_frames = []
    final_oracle = None

    for src_frame in source_fcf.test_frames:
        scf_frame = manager.construct_scf_structural(src_frame, alignment_map)
        if not scf_frame:
            continue

        _, adapted_oracle = manager.adapt_oracle(scf_frame, source_fcf.test_oracle)
        new_frames.append(scf_frame)
        if final_oracle is None:
            final_oracle = adapted_oracle

    if not new_frames:
        return None

    return SuspiciousCompositeFrame.from_fcf(
        source_fcf,
        target_operator_name=target_op_name,
        test_frames=new_frames,
        test_oracle=final_oracle,
        transfer_mode="structural",
        retrieval_scores=retrieval_scores,
    )


def generalize_semantically_llm(
    source_fcf: FaultCompositeFrame,
    target_op_name: str,
    tsl_dir: str,
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
    retrieval_scores: Optional[Dict[str, float]] = None,
) -> Optional[SuspiciousCompositeFrame]:
    print(f"    [LLM-TASK] Starting task for target '{target_op_name}'")

    target_tsl_path = Path(tsl_dir) / f"{target_op_name}_TSL.json"
    if not target_tsl_path.exists():
        print(f"    [!] Error: TSL file for '{target_op_name}' not found.")
        return None

    target_tsl_content = target_tsl_path.read_text(encoding="utf-8")
    source_fcf_json = json.dumps(source_fcf.to_dict(), indent=4)

    prompt = f"""
You are a senior software test engineer with a talent for identifying transferable DL-framework bug-triggering logic.

Your goal is to analyze a Fault Composite Frame (FCF) from a source operator and apply the same bug-triggering logic to a target operator to construct Suspicious Composite Frame (SCF) test frames.

--------------------
INPUT 1: SOURCE FCF FOR {source_fcf.operator_name}
The JSON below describes a reusable bug pattern, including the conditions that trigger it (`test_frames`) and the oracle (`test_oracle`).
{source_fcf_json}

--------------------
INPUT 2: TARGET TSL FOR {target_op_name}
The target SCF frames MUST satisfy this TSL unless the violation is intentionally represented as an expected handled exception.

<TARGET_TSL_TEXT>
{target_tsl_content}
</TARGET_TSL_TEXT>

YOUR TASK:

1. Understand the source FCF's bug-triggering logic rather than copying issue-specific constants blindly.

2. Generate SCF test frames for the target operator:
   * Each generated test frame object MUST be complete: every Category in TARGET_TSL_TEXT must appear as a key.
   * If the source FCF has multiple frames for a relation such as CPU vs. GPU, preserve the same frame count and comparison structure.
   * Keys MUST exactly match the Category names in TARGET_TSL_TEXT.
   * Values MUST be verbatim choices from TARGET_TSL_TEXT. Do not invent, rewrite, or annotate choices.

OUTPUT FORMAT:
Return only one JSON array of test frame objects. Do not include markdown fences, comments, or explanations.
"""

    try:
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=0,
        )
        content = chat_completion.choices[0].message.content
        content = re.sub(r"^```json\s*|\s*```$", "", content.strip(), flags=re.MULTILINE)
        if content.startswith("{"):
            content = f"[{content}]"

        parsed_frames = json.loads(content)
        if not isinstance(parsed_frames, list):
            return None

        manager = MigrationManager(target_tsl_content)
        scf_frames = []
        final_oracle = None
        for frame in parsed_frames:
            _, adapted_oracle = manager.adapt_oracle(frame, source_fcf.test_oracle)
            scf_frames.append(frame)
            if final_oracle is None:
                final_oracle = adapted_oracle

        if not scf_frames:
            return None

        return SuspiciousCompositeFrame.from_fcf(
            source_fcf,
            target_operator_name=target_op_name,
            test_frames=scf_frames,
            test_oracle=final_oracle,
            transfer_mode="semantic",
            retrieval_scores=retrieval_scores,
        )
    except Exception as exc:
        print(f"    [Error] LLM semantic transfer failed: {exc}")
        return None


def _derive_issue_id(source_path: str) -> str:
    stem = Path(source_path).stem
    return stem[len("pattern_") :] if stem.startswith("pattern_") else stem


def _retrieval_scores(op_info: Dict[str, Any]) -> Dict[str, float]:
    return {
        "semantic_score": op_info.get("Semantic Similarity", 0.0),
        "structural_score": op_info.get("Structural Similarity", 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 3: FCF-to-SCF Transfer")
    parser.add_argument(
        "--source_fcf",
        "--source_issue",
        dest="source_fcf",
        required=True,
        help="Path to the source FCF JSON file. --source_issue is kept for backward compatibility.",
    )
    parser.add_argument(
        "--tsl_dir",
        type=str,
        default="../1_test_specification_extraction/operator_test_specifications",
        help="Directory containing TSL files.",
    )
    parser.add_argument("--output_dir", type=str, default="scf_outputs")
    parser.add_argument("--api_key", "--openai_key", dest="api_key", help="OpenAI API key.")
    parser.add_argument("--base_url", type=str, default=None, help="Optional OpenAI-compatible base URL.")
    parser.add_argument("--model", type=str, default="o4-mini-2025-04-16")
    parser.add_argument("--struct_thresh", type=float, default=0.7)
    parser.add_argument("--sem_thresh", type=float, default=0.8)
    args = parser.parse_args()

    source_path = Path(args.source_fcf)
    if not source_path.exists():
        raise FileNotFoundError(f"Source FCF not found: {source_path}")

    source_fcf = FaultCompositeFrame.from_dict(json.loads(source_path.read_text(encoding="utf-8")))
    issue_id = _derive_issue_id(str(source_path))

    print(f"[Info] Retrieving targets for source FCF operator: {source_fcf.operator_name}...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    all_operators_data = load_tsl_database(args.tsl_dir)
    if not all_operators_data:
        print("[Error] TSL database is empty. Cannot perform retrieval.")
        return

    structural_ops, semantic_ops = classify_operators_for_migration(
        target_operator_name=source_fcf.operator_name,
        model=model,
        all_operators_data=all_operators_data,
        threshold_structural=args.struct_thresh,
        threshold_semantic=args.sem_thresh,
    )

    print(f"[Info] Found: {len(structural_ops)} structural, {len(semantic_ops)} semantic candidates.")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    for op_info in structural_ops:
        target_op = op_info["operator"]
        print(f" -> Structural FCF-to-SCF transfer to {target_op}...")
        scf = generalize_structurally(
            source_fcf,
            target_op,
            args.tsl_dir,
            op_info["Alignment Map"],
            retrieval_scores=_retrieval_scores(op_info),
        )
        if scf:
            out_path = Path(args.output_dir) / f"{issue_id}_STRUCT_{target_op}.json"
            out_path.write_text(json.dumps(scf.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        if semantic_ops:
            print("[Info] Skipping semantic SCF synthesis because no API key was provided.")
        return

    for op_info in semantic_ops:
        target_op = op_info["operator"]
        print(f" -> Semantic FCF-to-SCF transfer to {target_op}...")
        scf = generalize_semantically_llm(
            source_fcf,
            target_op,
            args.tsl_dir,
            api_key,
            args.model,
            base_url=args.base_url,
            retrieval_scores=_retrieval_scores(op_info),
        )
        if scf:
            out_path = Path(args.output_dir) / f"{issue_id}_SEM_{target_op}.json"
            out_path.write_text(json.dumps(scf.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
