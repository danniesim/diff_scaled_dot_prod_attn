"""
Anthropic PM Takehome Task Definition

This file contains:
- PROMPT: The challenge prompt given to the agent
- TOOLS: The tool definitions available to the agent
- TOOL_HANDLERS: The tool handler functions
- grading_func: Function that validates the agent's answer
"""

import traceback
import numpy as np

from collections.abc import Callable
from typing import Any, TypedDict

from anthropic.types import ToolUnionParam

from io import StringIO
from contextlib import redirect_stdout


class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    """
    try:
        namespace = {}
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, namespace, namespace)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}


def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}


# Tool definitions for Anthropic API
TOOLS: list[ToolUnionParam] = [
    {
        "name": "python_expression",
        "description": "Evaluates a Python expression",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Will be passed to exec(). Use print() to output something. Returns stdout. ",
                }},
            "required": ["expression"],
        },
    },
    {
        "name": "submit_answer",
        "description": "Submit the final answer",
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "description": "The final answer to submit"}},
            "required": ["answer"],
        },
    },
]

# Tool handlers mapping
TOOL_HANDLERS: dict[str, Callable[..., Any]] = {
    "python_expression": python_expression_tool,
    "submit_answer": submit_answer_tool,
}


# The challenge prompt
PROMPT = """Implement the differential scaled dot-product attention mechanism from the paper "Differential Transformer" (arXiv:2410.05258) using NumPy.

The function should take:
- Q: numpy array (batch_size, seq_len_q, d_model) – assume d_model even for partitioning
- K: numpy array (batch_size, seq_len_k, d_model)
- V: numpy array (batch_size, seq_len_k, d_v)
- mask: optional numpy array (batch_size, seq_len_q, seq_len_k), where 1 means attend, 0 means mask (default None)
- lambda_sub: float for subtraction weight (default 1.0)

It should return only the attention output: numpy array (batch_size, seq_len_q, d_v). Do not return attention weights or anything else.

Method: Partition Q and K into two equal groups (Q1, Q2 and K1, K2) along the last dimension (d_model / 2 each).
Compute scores1 = (Q1 @ K1.T) / sqrt(d_model/2), scores2 = (Q2 @ K2.T) / sqrt(d_model/2)
Apply mask to both if provided (add -1e9 where mask=0)
Then attn1 = softmax(scores1), attn2 = softmax(scores2)
Differential attn = attn1 - lambda_sub * attn2
Output = differential_attn @ V

Use np.float32 for computations. Handle general batch_size.

You can use the python_expression tool to test your code if needed, but do not include any test code, prints, or validation in the final submission.

Once complete, submit only the function definition code (starting from 'import numpy as np' up to the return statement) as a string using the submit_answer tool. Do not add any extra code beyond the function itself.

Example skeleton:
import numpy as np

def differential_scaled_dot_product_attention(Q, K, V, mask=None, lambda_sub=1.0):
    # Your code here
    return output
"""


def reference_differential_attention(Q, K, V, mask=None, lambda_sub=1.0):
    d_model = Q.shape[-1]
    assert d_model % 2 == 0, "d_model must be even"
    d_k_half = d_model // 2

    # Partition Q and K
    Q1, Q2 = np.split(Q, 2, axis=-1)
    K1, K2 = np.split(K, 2, axis=-1)

    # Compute scores
    scores1 = np.matmul(Q1, K1.transpose(0, 2, 1)) / np.sqrt(d_k_half)
    scores2 = np.matmul(Q2, K2.transpose(0, 2, 1)) / np.sqrt(d_k_half)

    if mask is not None:
        scores1 = scores1 + (1 - mask) * -1e9
        scores2 = scores2 + (1 - mask) * -1e9

    # Softmax with stability
    attn1 = np.exp(scores1 - np.max(scores1, axis=-1, keepdims=True))
    attn1 = attn1 / np.sum(attn1, axis=-1, keepdims=True)

    attn2 = np.exp(scores2 - np.max(scores2, axis=-1, keepdims=True))
    attn2 = attn2 / np.sum(attn2, axis=-1, keepdims=True)

    # Differential
    diff_attn = attn1 - lambda_sub * attn2

    return np.matmul(diff_attn, V)


# Grading function - validates the agent's submitted answer
def grading_func(result: Any) -> bool:
    """
    Validates the agent's answer.

    Args:
        result: The value returned from run_agent_loop (typically the submitted answer)

    Returns:
        True if the answer is correct, False otherwise
    """
    if not isinstance(result, str):
        return False

    code = result

    try:
        local_namespace = {'np': np}
        exec(code, local_namespace)
        func = local_namespace.get('differential_scaled_dot_product_attention')
        if not callable(func):
            return False

        np.random.seed(42)
        batch_size, seq_len_q, seq_len_k, d_model, d_v = 2, 4, 5, 6, 3  # d_model even

        Q = np.random.randn(batch_size, seq_len_q, d_model).astype(np.float32)
        K = np.random.randn(batch_size, seq_len_k, d_model).astype(np.float32)
        V = np.random.randn(batch_size, seq_len_k, d_v).astype(np.float32)

        # Test without mask
        output = func(Q, K, V)
        ref_output = reference_differential_attention(Q, K, V)
        if not np.allclose(output, ref_output, atol=1e-5):
            return False

        # Test with mask
        mask = np.random.randint(
            0, 2, (batch_size, seq_len_q, seq_len_k)).astype(
            np.float32)
        output = func(Q, K, V, mask=mask)
        ref_output = reference_differential_attention(Q, K, V, mask=mask)
        if not np.allclose(output, ref_output, atol=1e-5):
            return False

        # Test with lambda
        output = func(Q, K, V, lambda_sub=0.5)
        ref_output = reference_differential_attention(Q, K, V, lambda_sub=0.5)
        if not np.allclose(output, ref_output, atol=1e-5):
            return False

        return True
    except Exception as e:
        print(traceback.format_exc())
        return False
