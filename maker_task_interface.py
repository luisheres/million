"""
Generic Task Interface for MAKER Algorithm

This module provides a flexible interface for applying MAKER to any multi-step task.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple
from maker_algorithm import MAKER, MAKERConfig, SubtaskResult
import json


class MAKERTask(ABC):
    """
    Abstract base class for tasks that can be solved with MAKER

    To use MAKER on your task:
    1. Subclass MAKERTask
    2. Implement get_initial_state(), get_num_steps(), create_prompt_template(),
       create_parser(), and optionally create_format_checker()
    3. Call solve() to run MAKER on your task
    """

    @abstractmethod
    def get_initial_state(self) -> Any:
        """Return the initial state of the task"""
        pass

    @abstractmethod
    def get_num_steps(self) -> int:
        """Return the number of steps required to solve this task"""
        pass

    @abstractmethod
    def create_prompt_template(self) -> Callable[[Any, int], Tuple[str, str]]:
        """
        Create a function that generates prompts for each step

        Returns:
            Function that takes (state, step_num) and returns (system_prompt, user_prompt)
        """
        pass

    @abstractmethod
    def create_parser(self) -> Callable[[str], Tuple[Any, Any]]:
        """
        Create a function that parses LLM responses

        Returns:
            Function that takes response text and returns (action, next_state)
        """
        pass

    def create_format_checker(self) -> Optional[Dict[str, Any]]:
        """
        Create format checker for red-flagging (optional)

        Returns:
            Dict mapping field names to regex patterns, or None
        """
        return None

    def validate_result(self, results: List[SubtaskResult]) -> bool:
        """
        Validate the final results (optional override)

        Args:
            results: List of SubtaskResults from MAKER

        Returns:
            True if results are valid
        """
        return True

    def solve(self, config: Optional[MAKERConfig] = None) -> List[SubtaskResult]:
        """
        Solve this task using MAKER

        Args:
            config: Optional MAKER configuration (uses defaults if None)

        Returns:
            List of SubtaskResults
        """
        if config is None:
            config = MAKERConfig()

        maker = MAKER(config)

        results = maker.generate_solution(
            initial_state=self.get_initial_state(),
            num_steps=self.get_num_steps(),
            prompt_template=self.create_prompt_template(),
            parser=self.create_parser(),
            format_checker=self.create_format_checker(),
            progress_callback=self.progress_callback
        )

        return results

    def progress_callback(self, step: int, total: int, result: SubtaskResult):
        """Default progress callback (can be overridden)"""
        print(f"Step {step+1}/{total}: Votes={result.votes_required}, Samples={result.samples_drawn}")


class SequentialReasoningTask(MAKERTask):
    """
    Generic sequential reasoning task

    This is useful for tasks where you need to apply reasoning steps sequentially,
    like solving a math problem, writing a proof, or analyzing text.
    """

    def __init__(
        self,
        task_description: str,
        num_steps: int,
        step_instructions: List[str],
        initial_context: Optional[Dict] = None
    ):
        """
        Args:
            task_description: Overall description of the task
            num_steps: Number of reasoning steps
            step_instructions: List of instructions for each step
            initial_context: Optional initial context/data
        """
        self.task_description = task_description
        self.num_steps_value = num_steps
        self.step_instructions = step_instructions
        self.initial_context = initial_context or {}

    def get_initial_state(self) -> Dict:
        return {
            "step": 0,
            "context": self.initial_context,
            "previous_results": []
        }

    def get_num_steps(self) -> int:
        return self.num_steps_value

    def create_prompt_template(self) -> Callable[[Any, int], Tuple[str, str]]:
        def prompt_template(state: Dict, step_num: int) -> Tuple[str, str]:
            system_prompt = """You are a precise reasoning assistant.

CRITICAL RULES:
1. Perform ONLY the single step requested
2. Be concise but complete in your reasoning
3. Format your answer EXACTLY as specified
4. Build on previous steps but don't repeat their work

Your response MUST include:
- Your reasoning for this step
- result = <your answer for this step>
- confidence = <high/medium/low>
"""

            previous_results = state.get("previous_results", [])
            context_str = json.dumps(state.get("context", {}), indent=2)

            user_prompt = f"""TASK: {self.task_description}

STEP {step_num + 1}/{self.num_steps_value}:
{self.step_instructions[step_num] if step_num < len(self.step_instructions) else 'Complete the task'}

Context: {context_str}

Previous results: {json.dumps(previous_results, indent=2) if previous_results else 'None (first step)'}

Provide your answer in this format:
[Your reasoning here]

result = <your answer>
confidence = <high/medium/low>
"""

            return system_prompt, user_prompt

        return prompt_template

    def create_parser(self) -> Callable[[str], Tuple[str, Dict]]:
        def parser(response: str) -> Tuple[str, Dict]:
            import re

            # Extract result
            result_match = re.search(r'result\s*=\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
            if not result_match:
                raise ValueError("Could not parse result")

            result = result_match.group(1).strip()

            # Extract confidence
            confidence_match = re.search(
                r'confidence\s*=\s*(high|medium|low)',
                response,
                re.IGNORECASE
            )
            confidence = confidence_match.group(1) if confidence_match else "medium"

            # Create next state
            next_state = {
                "step": "step_value",  # Will be updated by MAKER
                "result": result,
                "confidence": confidence
            }

            return result, next_state

        return parser

    def create_format_checker(self) -> Dict[str, str]:
        return {
            "result": r'result\s*=',
            "confidence": r'confidence\s*=\s*(high|medium|low)'
        }


class CodeGenerationTask(MAKERTask):
    """
    Task for generating code step-by-step with MAKER

    Each step produces a piece of code that builds on previous steps.
    """

    def __init__(
        self,
        specification: str,
        language: str = "python",
        num_functions: int = 1
    ):
        self.specification = specification
        self.language = language
        self.num_functions = num_functions

    def get_initial_state(self) -> Dict:
        return {
            "specification": self.specification,
            "code_so_far": "",
            "functions_completed": 0
        }

    def get_num_steps(self) -> int:
        # One step per function + one for integration/testing
        return self.num_functions + 1

    def create_prompt_template(self) -> Callable[[Any, int], Tuple[str, str]]:
        def prompt_template(state: Dict, step_num: int) -> Tuple[str, str]:
            system_prompt = f"""You are an expert {self.language} programmer.

Write clean, well-documented code following best practices.

CRITICAL:
- Write ONLY the code for THIS step
- Ensure it integrates with previous code
- Include docstrings and comments
- Format: ```{self.language}...```

Response format:
code = ```{self.language}
<your code here>
```
description = <brief description of what this code does>
"""

            code_so_far = state.get("code_so_far", "")
            is_last_step = step_num == self.num_functions

            if is_last_step:
                user_prompt = f"""SPECIFICATION: {self.specification}

CODE SO FAR:
```{self.language}
{code_so_far}
```

FINAL STEP: Write integration/testing code that brings everything together.

Provide in the specified format.
"""
            else:
                user_prompt = f"""SPECIFICATION: {self.specification}

CODE SO FAR:
```{self.language}
{code_so_far}
```

STEP {step_num + 1}: Write the next function/component.

Provide in the specified format.
"""

            return system_prompt, user_prompt

        return prompt_template

    def create_parser(self) -> Callable[[str], Tuple[str, Dict]]:
        def parser(response: str) -> Tuple[str, Dict]:
            import re

            # Extract code block
            code_match = re.search(
                rf'```{self.language}\n(.*?)```',
                response,
                re.DOTALL | re.IGNORECASE
            )

            if not code_match:
                # Try without language specifier
                code_match = re.search(r'```\n(.*?)```', response, re.DOTALL)

            if not code_match:
                raise ValueError("Could not parse code block")

            code = code_match.group(1).strip()

            # Extract description
            desc_match = re.search(r'description\s*=\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
            description = desc_match.group(1).strip() if desc_match else "No description"

            next_state = {
                "code": code,
                "description": description
            }

            return code, next_state

        return parser

    def create_format_checker(self) -> Dict[str, str]:
        return {
            "code": r'```',
            "description": r'description\s*='
        }


# Example usage functions

def solve_math_problem(problem: str, num_steps: int = 3) -> List[SubtaskResult]:
    """
    Solve a math problem using MAKER

    Args:
        problem: The math problem to solve
        num_steps: Number of reasoning steps

    Returns:
        List of SubtaskResults
    """
    task = SequentialReasoningTask(
        task_description=f"Solve this math problem: {problem}",
        num_steps=num_steps,
        step_instructions=[
            "Identify what is being asked and what information is given",
            "Determine the approach and formula to use",
            "Perform the calculation and check the answer"
        ][:num_steps]
    )

    return task.solve()


def generate_code(specification: str, num_functions: int = 2) -> List[SubtaskResult]:
    """
    Generate code using MAKER

    Args:
        specification: What the code should do
        num_functions: Number of functions to generate

    Returns:
        List of SubtaskResults
    """
    task = CodeGenerationTask(
        specification=specification,
        language="python",
        num_functions=num_functions
    )

    return task.solve()


def solve_analysis_task(
    task: str,
    steps: List[str],
    context: Optional[Dict] = None
) -> List[SubtaskResult]:
    """
    Solve a general analysis task using MAKER

    Args:
        task: Description of the analysis task
        steps: List of step descriptions
        context: Optional context data

    Returns:
        List of SubtaskResults
    """
    analysis_task = SequentialReasoningTask(
        task_description=task,
        num_steps=len(steps),
        step_instructions=steps,
        initial_context=context
    )

    return analysis_task.solve()
