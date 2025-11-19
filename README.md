# MAKER Algorithm Implementation

**MAKER: Maximal Agentic decomposition, first-to-ahead-by-K Error correction, and Red-flagging**

This is a Python implementation of the MAKER algorithm from the paper:

> "Solving a Million-Step LLM Task with Zero Errors"
> Meyerson et al., 2025
> arXiv:2511.09030

## What is MAKER?

MAKER is a framework for solving complex, multi-step tasks with LLMs while achieving extremely high reliability. It achieves this through three core components:

### 1. **Maximal Agentic Decomposition (MAD)**
Break tasks into the smallest possible subtasks (m=1, where m = steps per subtask). Each Claude agent focuses on solving just ONE step of the problem.

**Why it works**: Smaller, focused tasks have higher success rates. A single agent trying to solve 1000 steps will almost certainly fail somewhere, but 1000 focused agents each solving 1 step can succeed.

### 2. **First-to-ahead-by-k Voting**
For each subtask, multiple agents independently solve it. The first answer to get `k` more votes than any other wins.

**Why it works**: Independent samples decorrelate errors. If the correct answer has probability `p > 0.5`, voting amplifies this to very high probability. With k=3, even p=0.99 becomes >0.9999.

### 3. **Red-flagging**
Discard LLM outputs that show signs of unreliability:
- Overly long responses (indicates confusion)
- Incorrectly formatted responses (indicates the model went off-track)

**Why it works**: Bad behaviors are correlated. A model that makes a formatting error is more likely to have made reasoning errors too.

## Key Results from the Paper

- **First system to solve a 1 million+ step task with ZERO errors**
- Scales log-linearly: cost grows as Θ(s ln s) where s = number of steps
- Smaller models often work better (cheaper per token, similar reliability)
- Non-reasoning models sufficient for execution tasks

## Installation

```bash
pip install anthropic
```

Set your Anthropic API key:
```bash
export ANTHROPIC_API_KEY="your-api-key-here"
```

## Quick Start

### Example 1: Multi-digit Multiplication

```python
from test_multiplication import simple_multiplication_task

# Multiply two numbers using MAKER
answer, votes = simple_multiplication_task("1234", "5678")
print(f"Answer: {answer}, Votes required: {votes}")
```

### Example 2: Sequential Reasoning

```python
from maker_task_interface import solve_math_problem

# Solve a word problem
results = solve_math_problem(
    "If a train travels 120 miles in 2 hours, how far will it travel in 5 hours at the same speed?",
    num_steps=3
)

for i, result in enumerate(results):
    print(f"Step {i+1}: {result.action}")
```

### Example 3: Code Generation

```python
from maker_task_interface import generate_code

# Generate code step by step
results = generate_code(
    specification="Create a function that finds the longest palindrome in a string",
    num_functions=2
)

# Combine all code
full_code = "\n\n".join(result.action for result in results)
print(full_code)
```

## Creating Custom Tasks

Subclass `MAKERTask` to apply MAKER to your own tasks:

```python
from maker_task_interface import MAKERTask
from maker_algorithm import MAKERConfig

class MyTask(MAKERTask):
    def get_initial_state(self):
        return {"step": 0, "data": "initial data"}

    def get_num_steps(self):
        return 5  # Number of steps in your task

    def create_prompt_template(self):
        def prompt_template(state, step_num):
            system = "You are a helpful assistant..."
            user = f"Step {step_num}: Do something with {state}"
            return system, user
        return prompt_template

    def create_parser(self):
        def parser(response):
            # Extract action and next_state from response
            action = response  # Parse the action
            next_state = {"step": "next"}  # Parse the state
            return action, next_state
        return parser

# Solve your task
task = MyTask()
results = task.solve(config=MAKERConfig(k=3))
```

## Configuration Options

```python
from maker_algorithm import MAKERConfig

config = MAKERConfig(
    k=3,                           # Voting threshold (higher = more reliable, more expensive)
    max_output_tokens=750,          # Red flag if response exceeds this (×4 for chars)
    temperature=0.1,                # Sampling temperature for diversity
    model="claude-sonnet-4-20250514"  # Claude model to use
)
```

## Theory & Scaling Laws

### Per-step Error Rate
The probability of getting a step correct with voting:
```
P(correct) = 1 / (1 + ((1-p)/p)^k)
```
where `p` is the base per-step success rate.

### Minimum k Required
To achieve target probability `t` of solving an s-step task:
```
k_min = ceil(ln(t^(-1/s) - 1) / ln((1-p)/p))
```

This grows logarithmically with s: **k_min = Θ(ln s)**

### Expected Cost
```
E[cost] ≈ (c × s × k) / (v × (2p - 1))
```
where:
- c = cost per LLM call
- s = number of steps
- k = voting threshold
- v = validity rate (fraction of non-red-flagged responses)
- p = per-step success rate given valid response

For MAD (m=1), this gives **Θ(s ln s)** scaling!

### Estimating Parameters

Before running expensive multi-step tasks, estimate `p` and `v` on a small sample:

```python
from maker_algorithm import estimate_per_step_error_rate, estimate_k_min, estimate_cost

# Test on 100 random steps
test_cases = [...]  # List of (state, expected_action, expected_next_state)

p, v = estimate_per_step_error_rate(
    maker,
    test_cases,
    prompt_template,
    parser
)

print(f"Per-step success rate: {p:.4f}")
print(f"Validity rate: {v:.4f}")

# Calculate minimum k for 95% success on 1000-step task
k_min = estimate_k_min(p, s=1000, t=0.95)
print(f"Minimum k: {k_min}")

# Estimate cost
cost_per_call = 0.003  # Example: $3 per million tokens
total_cost = estimate_cost(p, s=1000, k=k_min, c=cost_per_call, v=v)
print(f"Estimated cost: ${total_cost:.2f}")
```

## When to Use MAKER

MAKER is ideal for:
- ✅ **Execution tasks**: Following clear instructions with many steps
- ✅ **Verification-friendly tasks**: Where you can check correctness
- ✅ **High-reliability requirements**: Zero-error tolerance
- ✅ **Sequential dependencies**: Each step builds on previous ones
- ✅ **Decomposable tasks**: Can be broken into minimal subtasks

MAKER may not be ideal for:
- ❌ **Pure insight/creativity tasks**: Where there's no "correct" answer
- ❌ **Single-step tasks**: Overhead not worth it
- ❌ **Tasks requiring human judgment**: Where verification is subjective

## Architecture

```
maker_algorithm.py          # Core MAKER implementation
├── MAKER class            # Main algorithm (Algorithms 1-3 from paper)
├── MAKERConfig            # Configuration options
├── estimate_k_min()       # Calculate minimum voting threshold
└── estimate_cost()        # Predict total cost

maker_task_interface.py     # Generic task interfaces
├── MAKERTask              # Abstract base class for tasks
├── SequentialReasoningTask # For multi-step reasoning
└── CodeGenerationTask     # For generating code step-by-step

test_multiplication.py      # Multiplication example & tests
```

## Testing

Run the multiplication tests:

```bash
python test_multiplication.py
```

This will test MAKER on 2×2, 3×3, and 4×4 digit multiplication.

## Performance Characteristics

From the paper's experiments on Towers of Hanoi (20 disks, 1,048,575 steps):

| Model | Per-step error rate | k_min | Est. Cost |
|-------|---------------------|-------|-----------|
| GPT-4.1-mini | 0.22% | 3 | $3.5K |
| GPT-OSS-20B | 3.58% | 6 | $1.7K |
| O3-mini | 0.18% | 3 | $9.4K |

**Actual result**: ✅ **ZERO errors on 1,048,575 steps** with GPT-4.1-mini

## Examples of Test Tasks

### 1. **Multi-digit Multiplication** (included)
- Task: Multiply two large numbers
- Steps: 1 (using voting)
- Demonstrates: Basic MAKER with voting

### 2. **Towers of Hanoi** (from paper)
- Task: Move 20 disks from peg 0 to peg 2
- Steps: 1,048,575 (2^20 - 1)
- Demonstrates: Million-step scalability

### 3. **Long-form Writing**
- Task: Write a research paper
- Steps: Outline → Intro → Methods → Results → Discussion → Conclusion → Edit
- Demonstrates: Creative task decomposition

### 4. **Complex Calculation**
- Task: Calculate compound interest over 30 years with varying rates
- Steps: 30 (one per year)
- Demonstrates: Sequential dependencies

### 5. **Code Refactoring**
- Task: Refactor a large codebase
- Steps: Extract function → Rename variables → Add tests → Optimize → Document
- Demonstrates: Software engineering workflow

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{meyerson2025maker,
  title={Solving a Million-Step LLM Task with Zero Errors},
  author={Meyerson, Elliot and Paolo, Giuseppe and Dailey, Roberto and
          Shahrzad, Hormoz and Francon, Olivier and Hayes, Conor F and
          Qiu, Xin and Hodjat, Babak and Miikkulainen, Risto},
  journal={arXiv preprint arXiv:2511.09030},
  year={2025}
}
```

## License

This implementation follows the same license as the original repository.

## Contributing

Contributions welcome! Some ideas:
- Implement tasks from different domains
- Add support for semantic equivalence in voting (not just exact matches)
- Implement adaptive k selection
- Add cost tracking and optimization
- Create visualizations of the voting process

## FAQ

**Q: Why not just use a better LLM?**
A: The paper shows that even the best LLMs fail after a few hundred steps. MAKER with cheaper models outperforms expensive reasoning models on long tasks.

**Q: Isn't this expensive?**
A: It scales log-linearly (Θ(s ln s)), which is much better than exponential. For a 1M step task, you only need k≈3 votes per step, totaling ~3M calls. With cheap models, this is affordable.

**Q: What if my task can't be decomposed?**
A: Most complex real-world tasks (building software, following procedures, multi-step calculations) can be decomposed. If yours truly can't, MAKER may not apply.

**Q: How do I choose k?**
A: Estimate your per-step success rate `p`, then use `estimate_k_min(p, s, t)` to find the minimum k for your desired success probability `t`.

**Q: Can I use this with other LLMs?**
A: Yes! Just modify the `call_llm` method in the MAKER class to use your preferred API (OpenAI, local models, etc.).

## Acknowledgments

Implementation based on the research by Cognizant AI Lab and UT Austin. See the paper for full details and theoretical analysis.
