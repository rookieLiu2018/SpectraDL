# SpectraDL: A Historical Issue-Driven, Test Specification-Assisted Transfer Testing Approach for Deep Learning Frameworks via LLMs

This repository contains the replication package for **SpectraDL**. This approach leverages Large Language Models (LLMs) to extract test specifications, abstract historical bug patterns, and transfer them across deep learning frameworks to detect potential bugs.

# Getting Started

## Requirements

The experiments are conducted on a standard server environment.

* **Basic environment:** Python 3.8+, OpenAI API Key (Required).
* **Dependencies:** `openai`, `sentence-transformers`, `numpy`, `scipy`, `tqdm`.

## Step 1 - Environment Configuration

Clone the repo and install the required dependencies:

```bash
pip install openai sentence-transformers numpy scipy tqdm
```

## Step 2 - Run

We organize the codes according to the three main phases of SpectraDL. You can find detailed instructions below for each component.

### 1. Test Specification Extraction

Extracts structured Test Specification Language (TSL) from documentation.
Remember to provide your OpenAI API key.

```bash
cd 1_test_specification_extraction
python extract_specs.py \
  --input_file "aligned_documentation.json" \
  --output_dir "operator_test_specifications" \
  --openai_key "YOUR_API_KEY"
```

### 2. Bug Pattern Abstraction & Target Retrieval

Abstracts historical bugs into Fault Composite Frame and prepares for target retrieval.

```bash
cd ../2_Pattern_Abstraction&Target_Retrieval
python abstract_patterns.py \
  --issues_file "historical_issues.json" \
  --tsl_dir "../1_test_specification_extraction/operator_test_specifications" \
  --output_dir "bug_patterns" \
  --openai_key "YOUR_API_KEY"
```

### 3. Test Case Generation & Execution

This phase includes Bug Pattern Transfer, followed by Python code generation.

**3.1 Bug Pattern Transfer**
Automatically retrieves targets and transfers the bug pattern to generate Suspect Test Frames (STF).

```bash
cd ../3_Test_Case_Generation&Execution
python bug_pattern_transfer.py \
  --source_issue "../2_Pattern_Abstraction&Target_Retrieval/bug_patterns/pattern_example.json" \
  --tsl_dir "../1_test_specification_extraction/operator_test_specifications" \
  --output_dir "stf_outputs" \
  --openai_key "YOUR_API_KEY"
```

**3.2 Generate Python Tests**
Converts the STFs into executable Python test scripts.

```bash
python generate_tests.py \
  --input_stf_dir "stf_outputs" \
  --api_doc "../1_test_specification_extraction/aligned_documentation.json" \
  --output_dir "generated_tests" \
  --openai_key "YOUR_API_KEY"
```
