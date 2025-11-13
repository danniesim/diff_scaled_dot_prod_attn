from anthropic.types import ToolUnionParam
from typing import Any, TypedDict
from collections.abc import Callable
import numpy as np
import traceback
from io import StringIO
from contextlib import redirect_stdout

"""
Anthropic PM Takehome Task Definition

This file contains:
- PROMPT: The challenge prompt given to the agent
- TOOLS: The tool definitions available to the agent
- TOOL_HANDLERS: The tool handler functions
- grading_func: Function that validates the agent's answer
"""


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
PROMPT = """Implement the scaled dot-product attention mechanism from the paper "Attention Is All You Need" using NumPy.

The function should take:
- Q: numpy array (batch_size, seq_len_q, d_k)
- K: numpy array (batch_size, seq_len_k, d_k)
- V: numpy array (batch_size, seq_len_k, d_v)
- mask: optional numpy array (batch_size, seq_len_q, seq_len_k), where 1 means attend, 0 means mask (default None)

It should return only the attention output: numpy array (batch_size, seq_len_q, d_v). Do not return attention weights or anything else.

Formula: Attention(Q, K, V) = softmax((Q @ K.T) / sqrt(d_k)) @ V
Handle masking by adding a large negative value (e.g., -1e9) to the positions where mask=0 before softmax.

Use np.float32 for computations. Handle general batch_size, but assume it works for batch_size=1 as well.

You can use the python_expression tool to test your code if needed.

Once complete, submit the full function code as a string using the submit_answer tool.

Example skeleton:
import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Your code here
    return output
"""


def reference_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(d_k)
    if mask is not None:
        scores = scores + (1 - mask) * -1e9
    attn = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attn = attn / np.sum(attn, axis=-1, keepdims=True)
    return np.matmul(attn, V)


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
        func = local_namespace.get('scaled_dot_product_attention')
        if not callable(func):
            return False

        np.random.seed(42)
        batch_size, seq_len_q, seq_len_k, d_k, d_v = 2, 4, 5, 3, 3

        Q = np.random.randn(batch_size, seq_len_q, d_k).astype(np.float32)
        K = np.random.randn(batch_size, seq_len_k, d_k).astype(np.float32)
        V = np.random.randn(batch_size, seq_len_k, d_v).astype(np.float32)

        # Test without mask
        output = func(Q, K, V)
        ref_output = reference_attention(Q, K, V)
        if not np.allclose(output, ref_output, atol=1e-5):
            return False

        # Test with mask
        mask = np.random.randint(
            0, 2, (batch_size, seq_len_q, seq_len_k)).astype(
            np.float32)
        output = func(Q, K, V, mask)
        ref_output = reference_attention(Q, K, V, mask)
        if not np.allclose(output, ref_output, atol=1e-5):
            return False

        return True
    except Exception as e:
        print(traceback.format_exc())
        return False
