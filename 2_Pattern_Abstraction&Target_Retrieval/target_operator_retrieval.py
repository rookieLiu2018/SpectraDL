import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectradl.retrieval import classify_operators, load_all_tsl_data


def main():
    parser = argparse.ArgumentParser(description="SpectraDL Phase 2: Target Retrieval (Dual Mechanism)")
    parser.add_argument(
        "--target_op",
        type=str,
        required=True,
        help='Name of the source operator to retrieve transfer targets for, e.g. "acos".',
    )
    parser.add_argument(
        "--tsl_dir",
        type=str,
        default="../1_test_specification_extraction/operator_test_specifications",
        help="Directory containing SpectraDL TSL files.",
    )
    parser.add_argument("--struct_thresh", type=float, default=0.7)
    parser.add_argument("--sem_thresh", type=float, default=0.8)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    print("[Info] Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    all_ops = load_all_tsl_data(args.tsl_dir)
    if not all_ops:
        print("[Error] No TSL data loaded. Exiting.")
        return

    print(f"\n[Task] Finding transfer targets for: {args.target_op}")
    structural_ops, semantic_ops = classify_operators(
        args.target_op,
        model,
        all_ops,
        args.struct_thresh,
        args.sem_thresh,
    )

    print("\n" + "=" * 60)
    print(f"Retrieval Results for '{args.target_op}'")
    print("=" * 60)

    print(f"\n[Group 1: SCF Structural Mapping Candidates] (structure >= {args.struct_thresh})")
    if structural_ops:
        for op in structural_ops[:5]:
            print(
                f"  - {op['operator']:<20} | Struct: {op['structural_score']} | "
                f"Sem: {op['semantic_score']}"
            )
    else:
        print("  None found.")

    print(f"\n[Group 2: SCF Semantic Synthesis Candidates] (semantic >= {args.sem_thresh})")
    if semantic_ops:
        for op in semantic_ops[:5]:
            print(
                f"  - {op['operator']:<20} | Sem: {op['semantic_score']} | "
                f"Struct: {op['structural_score']}"
            )
    else:
        print("  None found.")


if __name__ == "__main__":
    main()
