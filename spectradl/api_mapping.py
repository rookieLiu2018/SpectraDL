"""Use the same operator and framework identifiers in both Phase 3 steps."""
import json
from pathlib import Path


def normalise_framework_key(framework: str) -> str:
    name = framework.strip().rstrip(".").casefold()
    return {"tensorflow": "tf", "pytorch": "torch", "paddlepaddle": "paddle"}.get(name, name)


def load_api_details(filepath):
    operators = json.loads(Path(filepath).read_text(encoding="utf-8"))
    return {
        op["operator_name"]: {
            normalise_framework_key(key): entry
            for key, entry in op["frameworks"].items()
            if entry and entry.get("api_name")
        }
        for op in operators
    }


def load_api_mapping(filepath):
    return {
        op: {key: entry["api_name"] for key, entry in frameworks.items()}
        for op, frameworks in load_api_details(filepath).items()
    }
