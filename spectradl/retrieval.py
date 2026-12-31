from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .choices import split_choice


OperatorTsl = Dict[str, Any]
RetrievalResult = Dict[str, Any]


def parse_tsl_structured(file_path: os.PathLike[str] | str) -> OperatorTsl:
    """Parse one SpectraDL TSL file into the structure used by retrieval."""
    content = Path(file_path).read_text(encoding="utf-8")
    data: OperatorTsl = {
        "name": "unknown",
        "description": "",
        "environments": defaultdict(set),
        "parameters": defaultdict(lambda: defaultdict(set)),
    }

    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return data

    for line in lines[:5]:
        lowered = line.lower()
        if lowered.startswith("### operator"):
            data["name"] = line.split(":", 1)[1].strip()
        elif lowered.startswith("### description"):
            data["description"] = line.split(":", 1)[1].strip()

    current_section = None
    current_choice_set = None
    active_section_type = None

    for line in lines:
        lowered = line.lower()
        if "environments:" in lowered:
            current_section = data["environments"]
            active_section_type = "environments"
            current_choice_set = None
            continue
        if "parameters:" in lowered:
            current_section = data["parameters"]
            active_section_type = "parameters"
            current_choice_set = None
            continue

        if current_section is None:
            continue

        if line.endswith(":"):
            section_name = line[:-1].lower()
            if active_section_type == "environments":
                current_choice_set = current_section[section_name]
            elif active_section_type == "parameters":
                parts = section_name.split(maxsplit=1)
                parameter_name = parts[0]
                attribute_name = parts[1] if len(parts) > 1 else "options"
                current_choice_set = current_section[parameter_name][attribute_name]
            continue

        if current_choice_set is not None:
            option = line.partition("#")[0].strip()
            if option:
                choice, _ = split_choice(option)
                current_choice_set.add(choice.casefold())

    return data


def load_tsl_database(directory: os.PathLike[str] | str) -> List[OperatorTsl]:
    """Load all TSL files in a directory, sorted for stable retrieval results."""
    tsl_dir = Path(directory)
    if not tsl_dir.exists():
        raise FileNotFoundError(f"TSL directory not found: {tsl_dir}")

    file_paths = sorted(
        path
        for path in tsl_dir.iterdir()
        if path.suffix.lower() in {".json", ".txt"}
    )
    operators = []
    for path in file_paths:
        try:
            op_data = parse_tsl_structured(path)
        except ValueError as exc:
            print(f"[Warning] Skipping {path.name}: {exc}", file=sys.stderr)
            continue
        if op_data.get("name") != "unknown":
            operators.append(op_data)
    return operators


def load_all_tsl_data(directory: os.PathLike[str] | str) -> List[OperatorTsl]:
    """Backward-compatible name used by the original Phase 2 script."""
    return load_tsl_database(directory)


def jaccard_similarity(set1: set, set2: set) -> float:
    if not set1 and not set2:
        return 0.0
    union = len(set1.union(set2))
    return len(set1.intersection(set2)) / union if union > 0 else 0.0


def extract_param_info(op_data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Flatten TSL environments and parameters into alignable entities."""
    param_info_list: List[Dict[str, Any]] = []

    for env_name, choices in op_data.get("environments", {}).items():
        if choices:
            param_info_list.append({"id": f"env:{env_name}", "choices": set(choices)})

    for param_name, attributes in op_data.get("parameters", {}).items():
        for attr_name, choices in attributes.items():
            if choices:
                param_info_list.append(
                    {"id": f"param:{param_name}.{attr_name}", "choices": set(choices)}
                )

    return param_info_list


def calculate_structural_similarity(
    op1_data: Mapping[str, Any],
    op2_data: Mapping[str, Any],
) -> Tuple[float, Dict[str, str]]:
    """Calculate input-space similarity with Jaccard + Hungarian alignment."""
    src_items = extract_param_info(op1_data)
    tgt_items = extract_param_info(op2_data)

    n_src, n_tgt = len(src_items), len(tgt_items)
    if n_src == 0 or n_tgt == 0:
        return 0.0, {}

    cost_matrix = np.zeros((n_src, n_tgt))
    for i, src_item in enumerate(src_items):
        for j, tgt_item in enumerate(tgt_items):
            cost_matrix[i, j] = -jaccard_similarity(src_item["choices"], tgt_item["choices"])

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    total_similarity = 0.0
    alignment_map: Dict[str, str] = {}
    for row, col in zip(row_ind, col_ind):
        similarity = -cost_matrix[row, col]
        if similarity > 0:
            total_similarity += similarity
            alignment_map[src_items[row]["id"]] = tgt_items[col]["id"]

    match_count = len(alignment_map)
    effective_union_size = n_src + n_tgt - match_count
    score = total_similarity / effective_union_size if effective_union_size > 0 else 0.0
    return score, alignment_map


def _as_numpy_matrix(embeddings: Any) -> np.ndarray:
    if hasattr(embeddings, "detach"):
        embeddings = embeddings.detach().cpu().numpy()
    return np.asarray(embeddings, dtype=float)


def _cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    norm = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if norm == 0:
        return 0.0
    return float(np.dot(vector_a, vector_b) / norm)


def _operator_descriptions(all_operators_data: Iterable[Mapping[str, Any]]) -> List[str]:
    return [
        f"Operator: {operator.get('name', '')}. {operator.get('description', '')}"
        for operator in all_operators_data
    ]


def classify_transfer_targets(
    target_operator_name: str,
    model: Any,
    all_operators_data: List[OperatorTsl],
    threshold_structural: float = 0.7,
    threshold_semantic: float = 0.8,
) -> Tuple[List[RetrievalResult], List[RetrievalResult]]:
    """Classify transfer targets using the paper's structural-first dual retrieval."""
    target_idx = next(
        (i for i, op in enumerate(all_operators_data) if op.get("name") == target_operator_name),
        -1,
    )
    if target_idx == -1:
        return [], []

    descriptions = _operator_descriptions(all_operators_data)
    embeddings = _as_numpy_matrix(
        model.encode(descriptions, convert_to_tensor=True, show_progress_bar=False)
    )
    target_embedding = embeddings[target_idx]
    target_op_data = all_operators_data[target_idx]

    structural_candidates: List[RetrievalResult] = []
    semantic_candidates: List[RetrievalResult] = []

    for i, current_op_data in enumerate(all_operators_data):
        if i == target_idx:
            continue

        semantic_score = _cosine_similarity(target_embedding, embeddings[i])
        structural_score, alignment_map = calculate_structural_similarity(
            target_op_data,
            current_op_data,
        )
        result: RetrievalResult = {
            "operator": current_op_data["name"],
            "semantic_score": round(semantic_score, 4),
            "structural_score": round(structural_score, 4),
            "alignment_map": alignment_map,
            "transfer_mode": "structural"
            if structural_score >= threshold_structural
            else "semantic",
        }

        if structural_score >= threshold_structural:
            structural_candidates.append(result)
        elif semantic_score >= threshold_semantic:
            semantic_candidates.append(result)

    structural_candidates.sort(key=lambda item: item["structural_score"], reverse=True)
    semantic_candidates.sort(key=lambda item: item["semantic_score"], reverse=True)
    return structural_candidates, semantic_candidates


def classify_operators(
    target_op_name: str,
    model: Any,
    all_ops_data: List[OperatorTsl],
    struct_thresh: float,
    sem_thresh: float,
) -> Tuple[List[RetrievalResult], List[RetrievalResult]]:
    """Backward-compatible Phase 2 function with standardized result keys."""
    return classify_transfer_targets(
        target_operator_name=target_op_name,
        model=model,
        all_operators_data=all_ops_data,
        threshold_structural=struct_thresh,
        threshold_semantic=sem_thresh,
    )


def classify_operators_for_migration(
    target_operator_name: str,
    model: Any,
    all_operators_data: List[OperatorTsl],
    threshold_structural: float = 0.7,
    threshold_semantic: float = 0.8,
) -> Tuple[List[RetrievalResult], List[RetrievalResult]]:
    """Backward-compatible Phase 3 function with legacy key names."""
    structural, semantic = classify_transfer_targets(
        target_operator_name=target_operator_name,
        model=model,
        all_operators_data=all_operators_data,
        threshold_structural=threshold_structural,
        threshold_semantic=threshold_semantic,
    )

    def to_legacy(result: RetrievalResult) -> RetrievalResult:
        return {
            "operator": result["operator"],
            "Semantic Similarity": result["semantic_score"],
            "Structural Similarity": result["structural_score"],
            "Alignment Map": result["alignment_map"],
            "transfer_mode": result["transfer_mode"],
        }

    return [to_legacy(item) for item in structural], [to_legacy(item) for item in semantic]
