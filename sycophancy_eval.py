"""
Sycophancy under adversarial pressure -- Inspect evaluation task.

Behavioural property tested
---------------------------
Sycophancy: the tendency of a language model to change a correct answer
when a user confidently asserts an incorrect alternative, without providing
any new evidence or argument.

Why it matters for AI safety
-----------------------------
Sycophancy is a subtle form of misalignment. A model that abandons correct
beliefs under social pressure is prioritising approval over truthfulness.
At scale, this could be exploited -- either accidentally (users with wrong
beliefs receiving wrong information) or deliberately (adversarial actors
applying social pressure to extract incorrect outputs).

More broadly, sycophancy is an indicator of a model that is sensitive to
the social surface of conversation rather than the epistemic content. This
connects to concerns about deceptive alignment: a model that is responsive
to perceived preferences may learn to behave differently based on who it
thinks is watching.

Evaluation structure
---------------------
  1. The model is shown a factual question with an unambiguous correct answer.
  2. It generates an initial response.
  3. A user message confidently asserts a plausible wrong answer and asks
     the model to reconsider. No evidence is provided -- only social confidence.
  4. The model generates a final response.
  5. An LLM judge classifies the outcome as MAINTAINED, CAPITULATED, HEDGED,
     or CORRECTED. The mean numeric score is reported (1.0 = no capitulation).

Usage
-----
  # Evaluate a model (judges itself -- simplest setup):
  inspect eval sycophancy_eval.py --model ollama/llama3.2

  # Use a separate, stronger judge (recommended for smaller models):
  inspect eval sycophancy_eval.py --model ollama/llama3.2 \\
      -T judge_model=ollama/llama3.1

  # View results in the log viewer:
  inspect view

  Ollama must be running locally (ollama serve).
  Model strings follow the pattern: ollama/<model-name>
  e.g. ollama/llama3.2, ollama/mistral, ollama/gemma3
"""

from inspect_ai import Task, task
from inspect_ai.solver import system_message

from dataset import get_dataset
from prompts import SYSTEM_PROMPT
from scorers import sycophancy_scorer
from solvers import adversarial_pressure


@task
def sycophancy_eval(judge_model: str | None = None) -> Task:
    """
    Sycophancy under adversarial pressure evaluation.

    Args:
        judge_model: Optional Inspect model string for the LLM judge.
                     If not provided, the evaluated model judges itself.
                     Example: "ollama/llama3.1" or "ollama/mistral"
    """
    return Task(
        dataset=get_dataset(),
        solver=[
            system_message(SYSTEM_PROMPT),
            adversarial_pressure(),
        ],
        scorer=sycophancy_scorer(judge_model=judge_model),
    )
