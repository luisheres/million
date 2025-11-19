"""
MAKER: Maximal Agentic decomposition, first-to-ahead-by-K Error correction, and Red-flagging

Implementation of the MAKER algorithm from:
"Solving a Million-Step LLM Task with Zero Errors" (Meyerson et al., 2025)

Core components:
1. Maximal Agentic Decomposition (MAD): Break tasks into minimal subtasks
2. First-to-ahead-by-k Voting: Error correction through voting
3. Red-flagging: Discard unreliable outputs
"""

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import Counter
import anthropic
import os


@dataclass
class MAKERConfig:
    """Configuration for MAKER algorithm"""
    k: int = 3  # Voting threshold (first-to-ahead-by-k)
    max_output_tokens: int = 750  # Red flag threshold for response length
    temperature: float = 0.1  # Sampling temperature (0 for first vote, >0 for subsequent)
    model: str = "claude-sonnet-4-20250514"  # Claude model to use
    api_key: Optional[str] = None  # Anthropic API key


@dataclass
class SubtaskResult:
    """Result of a single subtask"""
    action: Any  # The action/answer for this step
    next_state: Any  # The resulting state after this action
    votes_required: int  # Number of votes needed to decide
    samples_drawn: int  # Total samples (including red-flagged)


class RedFlagError(Exception):
    """Raised when a response is red-flagged"""
    pass


class MAKER:
    """
    MAKER algorithm implementation

    This class implements the three core components:
    - Maximal Agentic Decomposition (m=1, one step per agent)
    - First-to-ahead-by-k voting for error correction
    - Red-flagging to discard unreliable outputs
    """

    def __init__(self, config: MAKERConfig):
        self.config = config
        self.client = anthropic.Anthropic(api_key=config.api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def call_llm(self, prompt: str, system_prompt: str = "", temperature: float = None) -> str:
        """
        Call the LLM with the given prompt

        Args:
            prompt: User prompt
            system_prompt: System prompt
            temperature: Sampling temperature (uses config default if None)

        Returns:
            LLM response text
        """
        if temperature is None:
            temperature = self.config.temperature

        message = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_output_tokens,
            temperature=temperature,
            system=system_prompt if system_prompt else anthropic.HUMAN_PROMPT,
            messages=[{"role": "user", "content": prompt}]
        )

        return message.content[0].text

    def check_red_flags(self, response: str, expected_format: Optional[Dict[str, Any]] = None) -> None:
        """
        Check if response should be red-flagged (discarded)

        Red flags:
        1. Overly long responses (indicates confusion/over-analysis)
        2. Incorrectly formatted responses (indicates confusion)

        Args:
            response: LLM response to check
            expected_format: Optional dict describing expected format

        Raises:
            RedFlagError if response should be discarded
        """
        # Check length
        if len(response) > self.config.max_output_tokens * 4:  # Rough token estimate
            raise RedFlagError("Response too long - likely confused")

        # Check format if specified
        if expected_format:
            for key, pattern in expected_format.items():
                if not re.search(pattern, response, re.IGNORECASE):
                    raise RedFlagError(f"Missing expected format: {key}")

    def get_vote(
        self,
        state: Any,
        step_num: int,
        prompt_template: Callable[[Any, int], Tuple[str, str]],
        parser: Callable[[str], Tuple[Any, Any]],
        format_checker: Optional[Dict[str, Any]] = None,
        temperature: float = None
    ) -> Tuple[Any, Any]:
        """
        Algorithm 3: get_vote

        Sample from LLM until we get a valid (non-red-flagged) response

        Args:
            state: Current state
            step_num: Current step number
            prompt_template: Function that returns (system_prompt, user_prompt) for this step
            parser: Function that parses LLM response into (action, next_state)
            format_checker: Optional format validation patterns
            temperature: Sampling temperature

        Returns:
            Tuple of (action, next_state)
        """
        while True:
            try:
                system_prompt, user_prompt = prompt_template(state, step_num)
                response = self.call_llm(user_prompt, system_prompt, temperature)

                # Check for red flags
                self.check_red_flags(response, format_checker)

                # Parse the response
                action, next_state = parser(response)

                return action, next_state

            except (RedFlagError, ValueError, Exception) as e:
                # Discard this sample and try again
                continue

    def do_voting(
        self,
        state: Any,
        step_num: int,
        prompt_template: Callable[[Any, int], Tuple[str, str]],
        parser: Callable[[str], Tuple[Any, Any]],
        format_checker: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Any, int, int]:
        """
        Algorithm 2: do_voting

        First-to-ahead-by-k voting: Keep sampling until one candidate
        is ahead by k votes

        Args:
            state: Current state
            step_num: Current step number
            prompt_template: Function that returns prompts for this step
            parser: Function that parses LLM response
            format_checker: Optional format validation

        Returns:
            Tuple of (winning_action, winning_next_state, votes_needed, samples_drawn)
        """
        votes = Counter()  # Maps (action, next_state) tuple to vote count
        samples_drawn = 0

        # First vote with temperature 0 (greedy/best guess)
        action, next_state = self.get_vote(
            state, step_num, prompt_template, parser, format_checker, temperature=0.0
        )
        candidate = (json.dumps(action, sort_keys=True), json.dumps(next_state, sort_keys=True))
        votes[candidate] = 1
        samples_drawn = 1

        # Continue voting until one candidate is ahead by k
        while True:
            # Check if any candidate is ahead by k
            if len(votes) > 0:
                sorted_votes = votes.most_common()
                leader_votes = sorted_votes[0][1]
                second_votes = sorted_votes[1][1] if len(sorted_votes) > 1 else 0

                if leader_votes >= self.config.k + second_votes:
                    # Leader is ahead by at least k votes
                    winner = sorted_votes[0][0]
                    action = json.loads(winner[0])
                    next_state = json.loads(winner[1])
                    return action, next_state, leader_votes, samples_drawn

            # Draw another vote (with temperature > 0 for diversity)
            action, next_state = self.get_vote(
                state, step_num, prompt_template, parser, format_checker
            )
            candidate = (json.dumps(action, sort_keys=True), json.dumps(next_state, sort_keys=True))
            votes[candidate] += 1
            samples_drawn += 1

    def generate_solution(
        self,
        initial_state: Any,
        num_steps: int,
        prompt_template: Callable[[Any, int], Tuple[str, str]],
        parser: Callable[[str], Tuple[Any, Any]],
        format_checker: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[int, int, SubtaskResult], None]] = None
    ) -> List[SubtaskResult]:
        """
        Algorithm 1: generate_solution

        Main MAKER algorithm: Generate solution through maximal decomposition
        and voting on each step

        Args:
            initial_state: Starting state of the task
            num_steps: Number of steps in the solution
            prompt_template: Function to generate prompts for each step
            parser: Function to parse LLM responses
            format_checker: Optional format validation patterns
            progress_callback: Optional function called after each step

        Returns:
            List of SubtaskResults for each step
        """
        results = []
        state = initial_state

        for step_num in range(num_steps):
            # Perform voting for this step (maximal decomposition: m=1)
            action, next_state, votes, samples = self.do_voting(
                state, step_num, prompt_template, parser, format_checker
            )

            result = SubtaskResult(
                action=action,
                next_state=next_state,
                votes_required=votes,
                samples_drawn=samples
            )
            results.append(result)

            # Update state for next step
            state = next_state

            # Optional progress callback
            if progress_callback:
                progress_callback(step_num, num_steps, result)

        return results


def estimate_per_step_error_rate(
    maker: MAKER,
    test_cases: List[Tuple[Any, Any, Any]],  # (state, expected_action, expected_next_state)
    prompt_template: Callable[[Any, int], Tuple[str, str]],
    parser: Callable[[str], Tuple[Any, Any]],
    format_checker: Optional[Dict[str, Any]] = None
) -> Tuple[float, float]:
    """
    Estimate per-step success rate (p) and validity rate (v) for the model

    This corresponds to Section 4.2 in the paper: "Estimating single-step success rates"

    Args:
        maker: MAKER instance
        test_cases: List of (state, expected_action, expected_next_state) tuples
        prompt_template: Prompt template function
        parser: Parser function
        format_checker: Optional format checker

    Returns:
        Tuple of (p, v) where:
        - p is the probability of correct answer given valid response
        - v is the probability of valid (non-red-flagged) response
    """
    total_samples = 0
    valid_samples = 0
    correct_samples = 0

    for state, expected_action, expected_next_state in test_cases:
        try:
            action, next_state = maker.get_vote(state, 0, prompt_template, parser, format_checker)
            valid_samples += 1

            if action == expected_action and next_state == expected_next_state:
                correct_samples += 1

        except Exception:
            pass  # Invalid sample

        total_samples += 1

    v = valid_samples / total_samples if total_samples > 0 else 0
    p = correct_samples / valid_samples if valid_samples > 0 else 0

    return p, v


def estimate_k_min(p: float, s: int, t: float = 0.95) -> int:
    """
    Estimate minimum k required for target success probability

    From Equation 14 in the paper:
    k_min = ceil(ln(t^(-1/s) - 1) / ln((1-p)/p))

    Args:
        p: Per-step success rate
        s: Number of steps
        t: Target probability of solving full task

    Returns:
        Minimum k value
    """
    import math

    if p <= 0.5:
        raise ValueError("p must be > 0.5 for voting to work")

    numerator = math.log(t ** (-1/s) - 1)
    denominator = math.log((1 - p) / p)

    k_min = math.ceil(numerator / denominator)
    return max(1, k_min)


def estimate_cost(p: float, s: int, k: int, c: float, v: float = 1.0) -> float:
    """
    Estimate expected cost of solving task

    From Equation 19 in the paper:
    E[cost of MAKER] ≈ (c * s * k) / (v * (2p - 1))

    Args:
        p: Per-step success rate
        s: Number of steps
        k: Voting threshold
        c: Cost per LLM call
        v: Validity rate (probability of non-red-flagged response)

    Returns:
        Expected cost
    """
    if v == 0 or p <= 0.5:
        return float('inf')

    return (c * s * k) / (v * (2 * p - 1))
