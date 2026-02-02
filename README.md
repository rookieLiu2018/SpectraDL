# SpectraDL: A Historical Issue-Driven, Test Specification-Assisted Transfer Testing Approach for Deep Learning Frameworks via LLMs

This repository contains the replication package for **SpectraDL**. This approach leverages Large Language Models (LLMs) to extract test specifications, abstract historical bug patterns, and transfer them across deep learning frameworks to detect potential bugs.


## Usage Workflow

### Phase 1: Test Specification Extraction

Extract structured **Test Specification Language (TSL)** files from framework documentation.

- **Script:** `1_test_specification_extraction/extract_specs.py`
- **Output:** JSON TSL files saved in `operator_test_specifications/`

```bash
cd SpectraDL/1_test_specification_extraction

python extract_specs.py \
  --input_file "aligned_documentation.json" \
  --output_dir "operator_test_specifications" \
  --openai_key "YOUR_API_KEY"
```


### Phase 2: Pattern Abstraction & Target Retrieval

In this phase, historical issues are abstracted into **Error Knowledge Units (EKUs)**, and target operators are retrieved based on similarity.

- **Goal:** Generate the abstracted bug patterns and the `candidates.json` list required for the next phase.
- **Execution:** Run the scripts located in `2_Pattern_Abstraction&Target_Retrieval/` to produce the candidate mapping.


### Phase 3: Test Case Generation & Execution

This phase consolidates **Bug Pattern Transfer** and **Test Code Generation**.

#### Step 3.1: Bug Pattern Transfer

Transfer bug patterns from source operators to target operators using:

- **Structural generalization** (KM Algorithm)
- **Semantic generalization** (LLM)
- **Script:** `3_Test_Case_Generation&Execution/bug_pattern_transfer.py`
- **Output:** Generalized **Suspect Test Frames (STF)** in `stf_outputs/`

```bash
cd ../3_Test_Case_Generation&Execution

python bug_pattern_transfer.py \
  --source_issue "../path/to/source_issue.json" \
  --candidates_file "../path/to/candidates.json" \
  --tsl_dir "../1_test_specification_extraction/operator_test_specifications" \
  --output_dir "./stf_outputs" \
  --openai_key "YOUR_API_KEY"
```


#### Step 3.2: Code Generation

Convert the generalized **Suspect Test Frames (STF)** into executable Python test scripts for the target framework.
```
- **Script:** `3_Test_Case_Generation&Execution/generate_tests.py`
- **Output:** Executable `.py` test files (e.g., `tf_12345.py`) in `generated_tests/`

python generate_tests.py
```
