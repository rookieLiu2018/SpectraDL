# SpectraDL Pipeline

This document maps the camera-ready paper concepts to the public artifact.

## Phase 1: TSL Extraction

Code: `1_test_specification_extraction/extract_specs.py`

Input:

- `aligned_documentation.json`
- `generation_prompt.txt`

Output:

- `operator_test_specifications/*_TSL.json`

Paper concept:

- Test Specification Language (TSL)
- Category-Partition Method (CPM)
- Manual verification remains part of the artifact protocol.

## Phase 2: FCF Abstraction and Retrieval

Code:

- `2_Pattern_Abstraction&Target_Retrieval/abstract_patterns.py`
- `2_Pattern_Abstraction&Target_Retrieval/target_operator_retrieval.py`
- shared module: `spectradl/retrieval.py`

Input:

- historical issues and linked PR context
- source operator TSL
- target operator TSL database

Output:

- Fault Composite Frames (FCFs)
- structural and semantic retrieval candidates

Paper concept:

- FCF abstracts bug-triggering logic instead of replaying concrete issue inputs.
- Dual retrieval uses semantic intent and structural input-space similarity.

## Phase 3: SCF Construction and Execution

Code:

- `3_Test_Case_Generation&Execution/bug_pattern_transfer.py`
- `3_Test_Case_Generation&Execution/generate_tests.py`

Output:

- Suspicious Composite Frames (SCFs)
- generated executable Python tests

Paper concept:

- SCF adapts an FCF to a target operator.
- Constraint checking determines whether the original oracle is inherited or an
  expected handled exception oracle is used.
