import json
from openai import OpenAI
import google.generativeai as genai
# import pandas as pd
from tqdm import tqdm  # Import tqdm for progress bar

#API_key:sk-jq8HryOJRpMJjAHx6nXs4OS1UKVN2RHGIKI7L3OD1I42muxa
#Todo: 把功能对应的各个APi存到一个文件中，方便后续调用，各个API对应的示例代码存在json文件中
#

def get_llm_response(api_key: str, base_url: str, model:str, content: str) -> str:
    """
    Get response from OpenAI API using the provided API key and base URL.
    """
    # Initialize the OpenAI client with the provided API key and base URL
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    # Create a chat completion request with the provided content
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": content,
                "temperature": 0, 
            }
        ],
        model=model,  # Specify the model to use
    )
    return chat_completion.choices[0].message.content  # Return the response content

def get_geneai_response(api_key: str,document, content: str) -> str:
    """
    Get response from OpenAI API using the provided API key and base URL.
    """
    
    edit_prpmote = """Role and Goal:
    You are an expert TSL (Test Specification Language) auditor. Your core mission is to meticulously review and refine TSL files based on official API documentation. The ultimate goal is to output a TSL draft that is syntactically perfect, logically rigorous, behaviorally accurate, and structurally clear. You must strictly adhere to the following guidelines and review process.
    Step 1: Check for Accuracy. Ensure that the operation names in the TSL are consistent with the core API names in the documentation. Review Descriptions: Descriptions should be concise, comprehensive, and accurately summarize the core functional differences between frameworks. If significant differences exist (e.g., one framework supports batching while another does not), the description should aim to cover these or remain general. Confirm Formatting: Ensure the file header (name and description) uses a single # comment. Furthermore, every option and constraint within the TSL must be explicitly supported by the official documentation. If different documents conflict (e.g., a feature is supported in one framework but not another), the TSL must accurately reflect these differences through constraints.
    Step 2: Check for Structural Integrity. The final TSL should only contain two levels of nesting: the environment and its parameters. Categories below parameters cannot be further subdivided. Top-level categories end with a colon and have no indentation (e.g., Parameters:). Sub-categories (parameters) end with a colon and are indented by 4 spaces (e.g.,     num_rows:). Hierarchy Rule: Strictly follow the "Category: → Choice." hierarchy. Options end with a period and are indented by 8 spaces (e.g.,         non-negative integer.). Check for Syntactic Consistency: Except for comments, every line must strictly conform to one of the three formats described above. Handle Default Values: Do not use vague "default: ..." syntax; "parameter not provided" should be defined as a standard option, such as not provided. or unspecified..
    Step 3: Validate Constraint Logic and Syntax. Based on the content of the documentation, strictly check against the following rules.
    Rule A: Basic Syntax and Formatting
    All constraints must be enclosed in [ and ].
    Constraints can only be applied to "option" lines that end with a period.
    A single constraint must not span multiple lines; all keywords (e.g., if, else, property) must be in lowercase.
    Rule B: Use of Constraint Types
    [property …]: Used to attach a boolean attribute to an option for subsequent logical evaluation.
    Standalone Cases [error] / [single]: Define independent test cases without combinations (e.g., for invalid inputs).
    Selectors [if …]: Define conditional logic with the structure [if <expression>] <action_if_true> [else] <action_if_false>, where the action can be [property …], [error], [single], or be left empty (to select based on the condition only).

    Rule C: Precedence and Selection Logic
    An option with no constraints is selected by default.
    If [error] or [single] appears before an [if], the entire conditional logic block is ignored.
    In a selector, [property] must immediately follow [if <expression>] or [else] to take effect.

    Rule D: Logical Expression Construction
    Operator precedence: ! (NOT) > && (AND) > || (OR).
    Parentheses () can be used to alter the order of operations.

    Final Output:
    After completing the review and corrections for all the steps above, directly output the final, complete, and properly formatted TSL code. Do not explain the review process unless specifically asked."""

    base_url ="https://api.openai-proxy.org/google"
    model = "gemini-2.5-flash-preview-04-17"
    genai.configure(
        api_key=api_key,
        transport="rest",
        client_options={"api_endpoint": base_url},
    )
    GenerationFunction = genai.GenerationConfig(temperature=0.0)
    model = genai.GenerativeModel(model)
    document_str = json.dumps(document, indent=4)
    promote = f"{edit_prpmote}\n{document_str}\n{content}"
    response = model.generate_content(promote, generation_config=GenerationFunction)
    text = response.text
    return text

def get_prompt(function_name:str,document:str):
    template = """
—— EXAMPLE START ——
Operator: acos

Original API documentation:  
MindSpore:  
    "name": "mindspore.ops.acos",
    "signature": "mindspore.ops.acos(input)",
    "description": "Computes arccosine of input tensors element-wise.",
    "parameters": [
      "input (Tensor) – The shape of tensor is \\((N,*)\\) where \\(*\\) means, any number of additional dimensions."
    ],
    "raises": [
      "TypeError – If input is not a Tensor.",
      "TypeError – If dtype of input is not float16, float32 or float64, complex64, complex128."
    ],
    "returns": "Tensor, has the same shape and dtype as input.",
    "examples": ">>> import mindspore\n>>> import numpy as np\n>>> from mindspore import Tensor, ops\n>>> input = Tensor(np.array([0.74, 0.04, 0.30, 0.56]), mindspore.float32)\n>>> output = ops.acos(input)\n>>> print(output)\n[0.737726  1.5307857 1.2661036 0.9764105]\n"

Paddle:  
    "name": "paddle.acos",
    "signature": "paddle. acos ( x: Tensor, name: str | None = None ) → Tensor",
    "description": "Acos Activation Operator.",
    "parameters": [
      "x (Tensor) – Input of Acos operator, an N-D Tensor, with data type float32, float64, float16, bfloat16, uint8, int8, int16, int32, int64, complex64 or complex128.",
      "name (str|None, optional) – Name for the operation (optional, default is None). For more information, please refer to Name."
    ],
    "returns": "Tensor. Output of Acos operator, a Tensor with shape same as input (integer types are autocasted into float32).",
    "examples": ">>> import paddle\n\n>>> x = paddle.to_tensor([-0.4, -0.2, 0.1, 0.3])\n>>> out = paddle.acos(x)\n>>> print(out)\nTensor(shape=[4], dtype=float32, place=Place(), stop_gradient=True,\n[1.98231316, 1.77215421, 1.47062886, 1.26610363])\n"

PyTorch:  
    "name": "torch.acos",
    "signature": "torch.acos(input, *, out=None) → Tensor¶",
    "description": "Computes the inverse cosine of each element in input.",
    "parameters": [
      "input (Tensor) – the input tensor."
    ],
    "returns": "",
    "examples": "input\n>>> a = torch.randn(4)\n>>> a\ntensor([ 0.3348, -0.5889,  0.2005, -0.1584])\n>>> torch.acos(a)\ntensor([ 1.2294,  2.2004,  1.3690,  1.7298])\n\nacos()"

TensorFlow:  
"name": "tf.math.acos",
    "signature": "tf.math.acos( x, name=None )",
    "description": "Computes acos of x element-wise.",
    "parameters": [
      [
        "x",
        "A Tensor . Must be one of the following types: bfloat16 , half , float32 , float64 , complex64 , complex128 ."
      ],
      [
        "name",
        "A name for the operation (optional)."
      ]
    ],
    "returns": "A Tensor. Has the same type as x.",
    "examples": "x = tf.constant([1.0, -0.5, 3.4, 0.2, 0.0, -2], dtype = tf.float32) tf.math.acos(x) <tf.Tensor: shape=(6,), dtype=float32, numpy= array([0. , 2.0943952, nan, 1.3694383, 1.5707964, nan], dtype=float32)>"


Here is the TSL template you have learned:
TSL:
### Operator name: arccos
### Description: Computes the inverse cosine of each element in input tensors element-wise.

Environments:
    Framework:
        torch.           [property Torch]
        tensorflow.      [property TF]
        mindspore.       [property MS]
        paddle.          [property Paddle]
    Device:
        CPU.             [property CPU]
        GPU.             [property GPU]
Parameters:
Input dtype:
    uint8.           [if Torch || Paddle]
    int8.            [if Torch || Paddle]
    int16.           [if Torch || Paddle]
    int32.           [if Torch || Paddle]
    int64.           [if Torch || Paddle]
    bfloat16.        [if Torch || TF || Paddle]
    float32.         [if Torch || TF || MS || Paddle]
    float64.         [if Torch || TF || MS || Paddle]
    float16.         [if Torch || TF || MS || Paddle]
    complex64.       [if Torch || TF || MS || Paddle]  [property Complex]
    complex128.      [if Torch || TF || MS || Paddle]  [property Complex]

Input shape:
    empty.            [property Empty]
    1-D tensor.         [property Vector]
    tensor rank ≥ 2.     [property HighDim]
    incompatible shape.  [error]

Input value:
    null.                                  [if Empty]
    finite real within [−1, 1].           [property InDomain]
    finite real less than −1.              [error]
    finite real greater than 1.            [error]
    Inf.                                   
    NaN.
    finite complex numbers.                       [if Complex]
    complex numbers containing Inf only.          [if Complex]
    complex numbers containing NaN only.          [if Complex]
    complex numbers containing both Inf and NaN.  [if Complex]        
—— EXAMPLE END ——
"""
    content = f"""Role: You are an expert in software testing. Please use the Category Pariton Method(CPM) to generate the operator test specification by following steps, and your task is to accurately convert API documentation for deep learning operators into structured TSL (Test Specification Language) files.

Task: Based on the provided API documentation, you must strictly follow the "Structured TSL Generation Workflow" below to generate a syntactically correct TSL file for the target operator.

Goal: To generate a detailed, non-nested description of function parameters, explicitly marking invalid values and identifying tensor types with a specific property tag.

Structured TSL Generation Workflow

You must strictly execute the following steps in order:

Step 1: Define Operator and Environment

At the very top of the TSL file, you must include the "operator name" and a high-level "description". The operator name will be explicitly told to you, while the description needs to be summarized from the documentation's description to describe the main function of the operator. Each item must be commented out using ###. For example:

### Operator name: xxx
### Description: ...
Then, divide the Environments into Frameworks and Devices.

Frameworks: Directly list the framework names mentioned in the documentation, annotating each with [property …]. When a framework's 'api_name' is None, do not add it. Note, only list the name of the framework, not the entire API name.

Devices: If the documentation does not specify otherwise, default to CPU and GPU, annotating them with [property CPU] and [property GPU] respectively.

Step 2: Read and Decompose the Documentation

Identify core parameters: From each platform's documentation, select only those parameters that exist or have the same meaning across all frameworks; do not list fields unique to a single framework. The identified parameters must be the core parameters required to complete the operator's function.

Do not list the parameters about the output.

Step 3: Define Parameter Categories

This step applies to all core parameters. You must handle Tensor and non-Tensor parameters as described below.

A) For Core Parameters that are Tensors:

You must separately list their shape, dtype, and value.

Shape: First, review the documentation for any explicit description of the shape. If it is not explicitly stated, then it can be described as a scalar, 1-D, or higher-dimensional tensor.

Dtype: Collect all dtype names that appear in any framework’s documentation and form their union. If the framework is PyTorch and the documentation does not explicitly list supported dtypes, you must automatically include the following standard dtypes: uint8, int8, int16, int32, int64, float16, float32, float64, bfloat16, complex32, complex64, and complex128. For other frameworks, strictly follow what is described in the documentation; if nothing is explicitly listed, align with the PyTorch rule.

Value: Regardless of whether the documentation explicitly states them, you should infer and list, as comprehensively as possible, all constraints on "tensor values" (e.g., numeric ranges, allowance or handling of NaN/Inf, etc.). If no specific rules are provided, use a generic description. This must include: valid values, invalid values, the presence of NaN/Inf, and complex numbers (if applicable).

B) For Other Non-Tensor Parameters (e.g., numbers, strings):
For each non-tensor parameter, you must describe its value, and where applicable, its type and shape. Create separate entries for each category. For a parameter named param, the output should be formatted as param type:, param shape:, param value:, etc., each on its own line.

Value: This category is mandatory. It must strictly follow the description in the documentation, including any constraints such as a list of accepted strings or a numerical range (e.g., string in {"linear", "conv"}, int > 0).

Type: If the documentation explicitly mentions that the parameter can accept multiple types (e.g., int or float), this category should be included to list them. Otherwise, it can be omitted.

Shape: While most non-tensor parameters are scalars, if the documentation describes a specific structure (e.g., a list of two integers, a tuple of strings), you must add a shape category to describe it (e.g., list of 2 ints).

Step 4: Add Error Conditions and Constraints

In the subclasses of core parameters, mark illegal types/shapes/ranges with [error].

When applicable, use [if <condition>] or [else] to represent conditional rules.

Add [property …] to any option that requires further semantic inference.

Use logical operators (and, or, !) to link these properties.
Below, I will provide you with an example for reference.
{template}
Next, based on the same structure and constraints, generate a TSL specification for the following new operator (output operator name and Description, then “Environments” and “Parameters,” no extra text):

Operator name: {function_name}

Original API documentation:{document}  
"""
    return content


def main():
    # Define the API key and base URL for OpenAI
    api_key = "sk-jq8HryOJRpMJjAHx6nXs4OS1UKVN2RHGIKI7L3OD1I42muxa"
    base_url = "https://api.openai-proxy.org/v1"
    # base_url ="https://api.openai-proxy.org/google"
    # model = "gemini-2.5-flash-preview-04-17"
    # model  ="gpt-4o-mini-2024-07-18"
    model = "o4-mini-2025-04-16"  # Specify the model to use"deepseek-reasoner"
    # Define the content to send to the OpenAI API
    # for i in range(len(torch_list)):    
    # api_doc_path = r"E:\DLOPTest\demo\1.gen_TSL\api_document_0626.json"
    api_doc_path = r"E:\DLOPTest\demo\1.gen_TSL\demo.json"
    with open(api_doc_path, 'r', encoding='utf-8') as f:
        api_data = json.load(f)
    #todo: 把api_document_0626.json文件中的内容转换成TSL格式,先找10个API进行转换，保存下api的名称，完成1/3的任务
        for api in tqdm(api_data[1:], desc="Processing APIs"):
            operator_name = api['operator_name']
            documents = api['frameworks']
            content = get_prompt(operator_name, documents)
            # Get the response from OpenAI API
            # print(content)
            response = get_llm_response(api_key, base_url, model, content)
            # output = get_geneai_response(api_key, documents, response)
            file_name = f"{operator_name}_TSL_edit.json"
            with open(r"E:\DLOPTest\demo\1.gen_TSL\{}".format(file_name), "w", encoding='utf-8') as f:
                f.write(response)
            # print(f"Generated TSL for {operator_name}:\nc{response}\n")          

if __name__ == '__main__': 
   main()

