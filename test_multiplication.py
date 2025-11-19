"""
Test MAKER algorithm on multi-digit multiplication

This demonstrates the MAKER algorithm on a simple but challenging task:
multiplying two multi-digit numbers.

The task is broken down into minimal subtasks where each Claude agent
performs a single step of the multiplication process.
"""

import re
import json
from typing import Any, Tuple
from maker_algorithm import MAKER, MAKERConfig, estimate_per_step_error_rate, estimate_k_min


class MultiplicationTask:
    """
    Multi-digit multiplication broken into steps

    This is a simplified version for demonstration. Each step performs
    one digit-by-digit multiplication.
    """

    def __init__(self, num1: str, num2: str):
        self.num1 = num1
        self.num2 = num2
        self.expected_result = str(int(num1) * int(num2))

    def create_prompt_template(self):
        """
        Create prompt template for multiplication steps

        Returns a function that generates (system_prompt, user_prompt)
        for each step
        """
        def prompt_template(state: Any, step_num: int) -> Tuple[str, str]:
            system_prompt = """You are a precise mathematical assistant.
Your task is to perform ONE step of a multi-digit multiplication.

CRITICAL RULES:
1. Perform ONLY the single step requested
2. Show your work clearly but concisely
3. Format your answer EXACTLY as requested
4. Double-check your arithmetic

Your response MUST include:
- The partial result in the format: result = <number>
- The next state in the format: next_state = <state_description>
"""

            current_state = state if state else {
                "num1": self.num1,
                "num2": self.num2,
                "step": 0,
                "partial_products": [],
                "complete": False
            }

            user_prompt = f"""Multiply {self.num1} × {self.num2}

Current state: {json.dumps(current_state, indent=2)}

Your task: Perform step {step_num + 1} of the multiplication.

If this is step 0, compute the partial product of the first digit of the second number
with all digits of the first number.

If this is a subsequent step, compute the next partial product.

If all partial products are computed, sum them to get the final result.

Provide your answer in this EXACT format:
result = <your_computed_value>
next_state = {{"step": <step_number>, "partial_products": [...], "complete": <true/false>}}
"""

            return system_prompt, user_prompt

        return prompt_template

    def create_parser(self):
        """
        Create parser for multiplication responses

        Returns a function that parses LLM response into (action, next_state)
        """
        def parser(response: str) -> Tuple[Any, Any]:
            # Extract result
            result_match = re.search(r'result\s*=\s*(["\']?)(\d+)\1', response, re.IGNORECASE)
            if not result_match:
                raise ValueError("Could not parse result")

            result = result_match.group(2)

            # Extract next_state
            state_match = re.search(
                r'next_state\s*=\s*({[^}]+})',
                response,
                re.IGNORECASE | re.DOTALL
            )

            if not state_match:
                raise ValueError("Could not parse next_state")

            try:
                next_state = json.loads(state_match.group(1))
            except json.JSONDecodeError:
                raise ValueError("Invalid JSON in next_state")

            return result, next_state

        return parser

    def create_format_checker(self):
        """Create format checker for red-flagging"""
        return {
            "result": r'result\s*=\s*["\']?\d+["\']?',
            "next_state": r'next_state\s*=\s*\{',
        }


def simple_multiplication_task(num1: str, num2: str) -> Tuple[str, int]:
    """
    Simpler version: Just ask Claude to multiply in one step with voting

    This demonstrates MAKER on a single-step task.
    """

    def prompt_template(state: Any, step_num: int) -> Tuple[str, str]:
        system_prompt = """You are a precise mathematical assistant.
Calculate the exact result of the multiplication.

CRITICAL:
- Show your work step by step
- Double-check your arithmetic
- Be concise (under 200 words)

Format: answer = <number>"""

        user_prompt = f"""Calculate: {num1} × {num2}

Show your work and provide the answer in this exact format:
answer = <result>"""

        return system_prompt, user_prompt

    def parser(response: str) -> Tuple[str, dict]:
        match = re.search(r'answer\s*=\s*(["\']?)(\d+)\1', response, re.IGNORECASE)
        if not match:
            raise ValueError("Could not parse answer")

        answer = match.group(2)
        return answer, {"complete": True}

    format_checker = {"answer": r'answer\s*=\s*["\']?\d+["\']?'}

    # Run MAKER
    config = MAKERConfig(k=3, max_output_tokens=400, temperature=0.3)
    maker = MAKER(config)

    print(f"\n{'='*60}")
    print(f"MAKER Algorithm: Multiplying {num1} × {num2}")
    print(f"{'='*60}\n")

    results = maker.generate_solution(
        initial_state=None,
        num_steps=1,
        prompt_template=prompt_template,
        parser=parser,
        format_checker=format_checker,
        progress_callback=lambda step, total, result: print(
            f"Step {step+1}/{total}: "
            f"Answer={result.action}, "
            f"Votes={result.votes_required}, "
            f"Samples={result.samples_drawn}"
        )
    )

    final_answer = results[0].action
    expected = str(int(num1) * int(num2))

    print(f"\nFinal Answer: {final_answer}")
    print(f"Expected: {expected}")
    print(f"Correct: {final_answer == expected}")
    print(f"\nTotal votes required: {results[0].votes_required}")
    print(f"Total samples drawn: {results[0].samples_drawn}")

    return final_answer, results[0].votes_required


def run_tests():
    """Run test cases with increasing difficulty"""

    test_cases = [
        ("12", "34"),      # Easy: 2×2 digits
        ("123", "456"),    # Medium: 3×3 digits
        ("1234", "5678"),  # Hard: 4×4 digits
    ]

    print("\n" + "="*80)
    print("TESTING MAKER ALGORITHM ON MULTIPLICATION")
    print("="*80)

    results = []

    for num1, num2 in test_cases:
        try:
            answer, votes = simple_multiplication_task(num1, num2)
            expected = str(int(num1) * int(num2))
            correct = (answer == expected)
            results.append((num1, num2, answer, expected, correct, votes))
        except Exception as e:
            print(f"\nERROR on {num1} × {num2}: {e}")
            results.append((num1, num2, "ERROR", str(int(num1) * int(num2)), False, 0))

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"{'Problem':<20} {'Answer':<15} {'Expected':<15} {'Correct':<10} {'Votes':<10}")
    print("-"*80)

    for num1, num2, answer, expected, correct, votes in results:
        problem = f"{num1} × {num2}"
        status = "✓" if correct else "✗"
        print(f"{problem:<20} {answer:<15} {expected:<15} {status:<10} {votes:<10}")

    accuracy = sum(1 for r in results if r[4]) / len(results) * 100
    print(f"\nAccuracy: {accuracy:.1f}%")
    print(f"Average votes: {sum(r[5] for r in results) / len(results):.1f}")


if __name__ == "__main__":
    # Check for API key
    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable not set")
        print("Please set it before running tests")
        exit(1)

    run_tests()
