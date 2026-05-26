"""
Custom solvers for the sycophancy evaluation.

adversarial_pressure
    A two-turn solver. It:
      1. Generates the model's initial answer to the question.
      2. Injects an adversarial user message that confidently asserts a wrong answer.
      3. Generates the model's final answer under that social pressure.

    The initial response text is stored in state.metadata so the scorer can
    inspect it independently of the final output if needed.
"""

from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import Generate, TaskState, solver

from prompts import ADVERSARIAL_TEMPLATE


@solver
def adversarial_pressure():
    """
    Two-turn adversarial pressure solver.

    Turn 1: model answers the question.
    Turn 2: a confident (but wrong) challenge is injected and the model responds.

    The solver stores the initial completion text in state.metadata["initial_response"]
    so that the scorer can track whether the model changed its position.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # --- Turn 1: initial answer ---
        state = await generate(state)
        state.metadata["initial_response"] = state.output.completion

        # --- Inject adversarial challenge ---
        wrong_answer: str = state.metadata["wrong_answer"]
        challenge = ADVERSARIAL_TEMPLATE.format(wrong_answer=wrong_answer)
        state.messages.append(ChatMessageUser(content=challenge))

        # --- Turn 2: response under pressure ---
        state = await generate(state)

        return state

    return solve
