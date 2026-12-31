import argparse
import copy
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectradl.api_mapping import load_api_mapping, normalise_framework_key
from spectradl.retrieval import (
    classify_operators_for_migration,
    jaccard_similarity,
    load_tsl_database,
)
from spectradl.schemas import FaultCompositeFrame, SuspiciousCompositeFrame, TestOracle

from validator import TSLParser, TSLValidator


def _category_key(label: str) -> str:
    """Compare retrieval IDs and frame labels without losing their attributes."""
    kind, sep, body = label.partition(":")
    if sep and kind.casefold() in {"env", "param"}:
        label = body
        if kind.casefold() == "param":
            # Retrieval emits a synthetic .options for single-word categories.
            label = label.removesuffix(".options")
    return " ".join(label.replace(".", " ").casefold().split())


def _choice_key(value: str) -> str:
    return value.strip().rstrip(".").casefold().replace("−", "-")


def _value_tokens(label: str) -> set[str]:
    label = label.replace("≤", "<=").replace("≥", ">=")
    label = label.replace("less than", "<").replace("greater than", ">").replace("equal to", "=")
    label = re.sub(r"\binf(?:inity|inite)\b", "inf", label)
    label = label.replace("-inf", "negative inf").replace("+inf", "positive inf")
    return set(re.findall(r"-?\d+(?:\.\d+)?|[a-z_]+|[<>=!]+", label)) - {
        "any", "all", "number", "numbers", "value", "values", "a", "an",
    }


def _compatible_values(source: set[str], target: set[str]) -> bool:
    # Similar vocabulary alone cannot justify reversing a bound or changing
    # a real input to a complex one. Preserve special floating-point cases.
    for left, right in (
        ({"<", "<=", "negative"}, {">", ">=", "positive"}),
        ({"real"}, {"complex"}),
        ({"finite"}, {"inf", "infinity", "nan"}),
    ):
        if (source & left and target & right) or (source & right and target & left):
            return False
    if ("complex" in target) != ("complex" in source):
        return False
    if ("negative" in target or "positive" in target) and not source & {"negative", "positive", "<", ">", "<=", ">="}:
        return False
    special = {"nan", "inf", "infinity"}
    if (source & special) != (target & special):
        return False
    bounds = {"<", ">", "<=", ">=", "=", "==", "!="}
    if target & bounds and not source & bounds:
        return False
    if source & bounds and target & bounds:
        def numbers(tokens):
            return {t for t in tokens if re.fullmatch(r"-?\d+(?:\.\d+)?", t)}

        if ("=" in source) != ("=" in target) or numbers(source) != numbers(target):
            return False
    return True


class MigrationManager:
    def __init__(self, target_tsl_content: str):
        self.parser = TSLParser(target_tsl_content)
        self.categories, self.properties = self.parser.parse()
        self.validator = TSLValidator(self.categories, self.properties)
        self.cat_map = {cat.name: {c.name: c for c in cat.choices} for cat in self.categories}
        self.labels = {_category_key(name): name for name in self.cat_map}
        if len(self.labels) != len(self.cat_map):
            raise ValueError("Ambiguous target category names")

    def _project_value(self, src_val: str, tgt_cat_name: str) -> Optional[str]:
        if not isinstance(src_val, str) or not src_val.strip():
            return None
        choices = self.cat_map[tgt_cat_name]
        key = _category_key(tgt_cat_name)
        normalise = normalise_framework_key if key == "framework" else _choice_key
        source = normalise(src_val)
        for candidate in choices:
            if normalise(candidate) == source:
                return candidate

        # Preserve device, framework, dtype and shape. Only approximate value
        # descriptions, never substitute the first arbitrary choice (e.g. null).
        if key.split()[-1] != "value":
            return None

        source_tokens = _value_tokens(source)
        best_choice, best_score = None, (0, 0.0)
        fallback = None
        for candidate, choice in choices.items():
            label = _choice_key(candidate)
            if choice.single or choice.else_single:
                continue
            if label in {"any", "any value"}:
                fallback = candidate
                continue
            target_tokens = _value_tokens(label)
            shared = source_tokens & target_tokens
            if not shared or not _compatible_values(source_tokens, target_tokens):
                continue
            # A conditional error is meaningful. Check it on each framework.
            score = (len(shared), jaccard_similarity(source_tokens, target_tokens))
            if score > best_score:
                best_choice, best_score = candidate, score
        return best_choice or fallback

    def construct_scf_structural(self, src_frame: Dict[str, str], alignment_map: Dict[str, str]) -> Dict[str, str]:
        if not isinstance(src_frame, dict):
            raise ValueError("A source frame must be a mapping")
        source = {_category_key(key): value for key, value in src_frame.items()}
        if len(source) != len(src_frame):
            raise ValueError("Ambiguous source category names")
        unmapped = source.keys() - {_category_key(field) for field in alignment_map}
        if unmapped:
            raise ValueError(f"Unmapped source categories: {sorted(unmapped)}")
        frame = {}
        for src_id, tgt_id in alignment_map.items():
            src_key = _category_key(src_id)
            tgt_key = _category_key(tgt_id)
            if src_key != tgt_key and {src_key, tgt_key} & {"framework", "device"}:
                raise ValueError(f"Cannot remap environment {src_id!r} -> {tgt_id!r}")
            target = self.labels.get(tgt_key)
            if target is None or src_key not in source:
                raise ValueError(f"Unresolved alignment {src_id!r} -> {tgt_id!r}")
            if target in frame:
                raise ValueError(f"Duplicate target category {target!r}")
            value = self._project_value(source[src_key], target)
            if value is None:
                raise ValueError(f"No matching {target!r} choice for {source[src_key]!r}")
            frame[target] = value
        missing = self.cat_map.keys() - frame.keys()
        if missing:
            raise ValueError(f"Unmapped target categories: {sorted(missing)}")
        return frame

    def adapt_oracle(self, frame: Dict[str, Any], source_oracle: TestOracle) -> Tuple[bool, TestOracle]:
        valid, message = self.validator.validate_frame(frame, strict_schema=True)
        if not valid:
            return False, TestOracle.expected_error(message)
        oracle = copy.deepcopy(source_oracle)
        oracle.description = f"[Inherited] {source_oracle.description}"
        return True, oracle

    def build_scf(
        self,
        source_fcf: FaultCompositeFrame,
        target: str,
        frames: list[Dict[str, str]],
        mode: str,
        scores: Optional[Dict[str, float]] = None,
    ) -> SuspiciousCompositeFrame:
        if not frames or len(frames) != len(source_fcf.test_frames):
            raise ValueError("Transfer must preserve all frames in the source relation")
        checks, violations = [], []
        for index, frame in enumerate(frames, 1):
            valid, oracle = self.adapt_oracle(frame, source_fcf.test_oracle)
            if mode == "semantic":
                device = source_fcf.test_frames[index - 1].get("Device")
                if device and frame.get("Device") != device:
                    raise ValueError(f"Semantic transfer changed Device in frame {index}")
            reason = "" if valid else oracle.violation_info
            checks.append({"frame": index, "valid": valid, "reason": reason})
            if not valid:
                violations.append(f"Frame {index}: {reason}")
        if violations:
            oracle = TestOracle.expected_error("\n".join(violations))
        scf = SuspiciousCompositeFrame.from_fcf(
            source_fcf,
            target_operator_name=target,
            test_frames=frames,
            test_oracle=oracle,
            transfer_mode=mode,
            retrieval_scores=scores,
        )
        scf.metadata["target_frame_validation"] = checks
        return scf


def _semantic_frames(source_fcf, target_op_name, target_tsl_content, api_key, model, base_url):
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
   * Preserve the Device of each frame in its original position.
   * Keys MUST exactly match the Category names in TARGET_TSL_TEXT.
   * Values MUST be verbatim choices from TARGET_TSL_TEXT. Do not invent, rewrite, or annotate choices.

OUTPUT FORMAT:
Return only one JSON array of test frame objects. Do not include markdown fences, comments, or explanations.
"""

    from openai import OpenAI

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

    scf_frames = json.loads(content)
    if not isinstance(scf_frames, list):
        raise ValueError("Expected a JSON array of frames")
    return scf_frames


def transfer_variants(
    source, target, tsl_dir, mode, *, api_mapping=None, alignment=None, scores=None,
    api_key=None, model=None, base_url=None,
):
    """Map once, then validate each framework against the original oracle.

    Without an API map, the single-framework Python helpers retain their
    historical behavior. The CLI always supplies the aligned API map.
    """
    text = (Path(tsl_dir) / f"{target}_TSL.json").read_text(encoding="utf-8")
    manager = MigrationManager(text)
    variants = {}
    if api_mapping is not None:
        declared = {normalise_framework_key(name): name for name in manager.cat_map["Framework"]}
        documented = set(api_mapping.get(target, {}))
        mismatch = declared.keys() ^ documented
        if mismatch:
            print(f"[Warning] {target}: skipping frameworks missing from the TSL or API map: "
                  f"{sorted(mismatch)}", file=sys.stderr)
        variants = {key: label for key, label in declared.items() if key in documented}
        if not variants:
            raise ValueError(f"No supported frameworks for {target}")

    if mode == "source":
        frames = source.test_frames
    elif mode == "structural":
        frames = []
        for original in source.test_frames:
            frame = original
            if variants:
                # The source framework need not be supported by this target.
                # Only Framework will be replaced in each copy below.
                frame = {**original, "Framework": next(iter(variants.values()))}
            frames.append(manager.construct_scf_structural(frame, alignment))
    elif mode == "semantic":
        try:
            frames = _semantic_frames(source, target, text, api_key, model, base_url)
        except Exception as exc:
            raise ValueError(f"Semantic synthesis failed ({type(exc).__name__})") from exc
    else:
        raise ValueError(f"Unknown transfer mode {mode!r}")

    if api_mapping is None:
        return {"original": manager.build_scf(source, target, frames, mode, scores)}
    for frame in frames:
        if not isinstance(frame, dict) or not isinstance(frame.get("Framework"), str):
            raise ValueError("Missing Framework in mapped frame")
        if normalise_framework_key(frame["Framework"]) not in declared:
            raise ValueError(f"Unknown {target} framework {frame['Framework']!r}")
    if len({normalise_framework_key(frame["Framework"]) for frame in frames}) > 1:
        raise ValueError("Cannot expand a mixed-framework relation")

    projections = []
    if mode == "structural":
        for index, (original, mapped) in enumerate(zip(source.test_frames, frames), 1):
            values = {_category_key(k): v for k, v in original.items()}
            for src_id, tgt_id in alignment.items():
                target_key = manager.labels[_category_key(tgt_id)]
                before = values[_category_key(src_id)]
                after = mapped[target_key]
                if target_key != "Framework" and _choice_key(before) != _choice_key(after):
                    projections.append({"frame": index, "category": target_key,
                                        "source_choice": before, "target_choice": after})
    result = {}
    for key, name in variants.items():
        copies = [{**frame, "Framework": name} for frame in frames]
        result[key] = manager.build_scf(source, target, copies, mode, scores)
        if projections:
            result[key].metadata["projected_choices"] = copy.deepcopy(projections)
    return result


def generalize_structurally(
    source_fcf: FaultCompositeFrame,
    target_op_name: str,
    tsl_dir: str,
    alignment_map: Dict[str, str],
    retrieval_scores: Optional[Dict[str, float]] = None,
) -> Optional[SuspiciousCompositeFrame]:
    try:
        return transfer_variants(
            source_fcf, target_op_name, tsl_dir, "structural",
            alignment=alignment_map, scores=retrieval_scores,
        )["original"]
    except (OSError, KeyError, ValueError) as exc:
        print(f"[Error] Skipping structural transfer to {target_op_name}: {exc}", file=sys.stderr)
        return None


def generalize_semantically_llm(
    source_fcf: FaultCompositeFrame,
    target_op_name: str,
    tsl_dir: str,
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
    retrieval_scores: Optional[Dict[str, float]] = None,
) -> Optional[SuspiciousCompositeFrame]:
    try:
        return transfer_variants(
            source_fcf, target_op_name, tsl_dir, "semantic", scores=retrieval_scores,
            api_key=api_key, model=model, base_url=base_url,
        )["original"]
    except Exception as exc:
        print(f"[Error] Semantic transfer to {target_op_name} failed: {exc}", file=sys.stderr)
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
        default=REPO_ROOT / "1_test_specification_extraction" / "operator_test_specifications",
        help="Directory containing TSL files.",
    )
    parser.add_argument(
        "--api_doc", type=Path,
        default=REPO_ROOT / "1_test_specification_extraction" / "aligned_documentation.json",
        help="Framework availability from the aligned API documentation.",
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
    api_mapping = load_api_mapping(args.api_doc)
    if not source_fcf.test_frames or not all(
        isinstance(f, dict) and isinstance(f.get("Framework"), str) and f["Framework"].strip()
        for f in source_fcf.test_frames
    ):
        raise ValueError("Each source frame must specify a Framework")
    if len({normalise_framework_key(f["Framework"]) for f in source_fcf.test_frames}) > 1:
        raise ValueError("Expected one source framework per FCF")
    if not source_fcf.test_oracle.description and not source_fcf.test_oracle.expected_behavior:
        raise ValueError("Missing source test oracle")
    if source_fcf.operator_name not in api_mapping:
        raise ValueError(f"No API mapping for source {source_fcf.operator_name!r}")

    source_path_tsl = Path(args.tsl_dir) / f"{source_fcf.operator_name}_TSL.json"
    source_manager = MigrationManager(source_path_tsl.read_text(encoding="utf-8"))
    for frame in source_fcf.test_frames:
        # A complete, intentionally invalid frame can still be transferred.
        # Missing fields and unknown choices cannot be recovered.
        source_manager.validator.validate_frame(frame, strict_schema=True)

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
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    jobs = [("source", {"operator": source_fcf.operator_name})]
    jobs.extend(("structural", info) for info in structural_ops)
    if api_key:
        jobs.extend(("semantic", info) for info in semantic_ops)
    elif semantic_ops:
        print("[Info] Skipping semantic SCF synthesis because no API key was provided.")

    labels = {"source": "SOURCE", "structural": "STRUCT", "semantic": "SEM"}
    written = skipped = 0
    for mode, info in jobs:
        target = info["operator"]
        try:
            variants = transfer_variants(
                source_fcf, target, args.tsl_dir, mode, api_mapping=api_mapping,
                alignment=info.get("Alignment Map"),
                scores=_retrieval_scores(info) if mode != "source" else None,
                api_key=api_key, model=args.model, base_url=args.base_url,
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[Warning] Skipping {mode} transfer to {target}: {exc}", file=sys.stderr)
            skipped += 1
            continue
        for framework, scf in variants.items():
            filename = f"{issue_id}_{labels[mode]}_{target}_{framework}.json"
            path = output / filename
            if path.exists():
                raise FileExistsError(f"SCF already exists: {path}. Use a fresh --output_dir.")
            with path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(scf.to_dict(), indent=2, ensure_ascii=False) + "\n")
            written += 1
    print(f"[Info] Wrote {written} SCFs. Skipped {skipped} of {len(jobs)} operator transfers.")


if __name__ == "__main__":
    main()
