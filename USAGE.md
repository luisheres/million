# MAKER Algorithm - Usage Guide

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set your API key
export ANTHROPIC_API_KEY="your-api-key-here"
```

### 2. Run the Demo

```bash
python demo_maker.py
```

This will present an interactive menu with several demonstrations:
1. Multi-digit multiplication with voting
2. Multi-step sequential reasoning
3. Step-by-step code generation
4. Custom text analysis

### 3. Run Tests

```bash
python test_multiplication.py
```

This tests MAKER on multiplication tasks of increasing difficulty.

## Using MAKER in Your Own Code

### Option 1: Use Built-in Task Types

```python
from maker_task_interface import solve_math_problem, generate_code, solve_analysis_task

# Solve a math problem
results = solve_math_problem(
    "What is 15% of 240?",
    num_steps=2
)

# Generate code
results = generate_code(
    specification="Function to reverse a linked list",
    num_functions=1
)

# Analyze text
results = solve_analysis_task(
    task="Analyze this product review",
    steps=["Identify sentiment", "Extract key points", "Suggest improvements"],
    context={"review": "The product is great but expensive..."}
)
```

### Option 2: Create a Custom Task

```python
from maker_task_interface import MAKERTask
from maker_algorithm import MAKERConfig
import re

class MyCustomTask(MAKERTask):
    """Your custom task implementation"""

    def __init__(self, my_input):
        self.input = my_input

    def get_initial_state(self):
        """Return starting state"""
        return {"input": self.input, "step": 0}

    def get_num_steps(self):
        """Return number of steps"""
        return 3  # Adjust based on your task

    def create_prompt_template(self):
        """Create prompt generator"""
        def prompt_template(state, step_num):
            system_prompt = "You are a helpful assistant..."
            user_prompt = f"Step {step_num + 1}: Process {state['input']}"
            return system_prompt, user_prompt
        return prompt_template

    def create_parser(self):
        """Create response parser"""
        def parser(response):
            # Extract your answer format
            match = re.search(r'answer\s*=\s*(.+)', response, re.IGNORECASE)
            if not match:
                raise ValueError("Could not parse response")

            answer = match.group(1).strip()
            next_state = {"step": "next"}  # Update state
            return answer, next_state
        return parser

    def create_format_checker(self):
        """Optional: Check response format"""
        return {"answer": r'answer\s*='}

# Use your task
task = MyCustomTask(my_input="test data")
results = task.solve(config=MAKERConfig(k=3))

# Access results
for i, result in enumerate(results):
    print(f"Step {i+1}: {result.action}")
    print(f"  Votes: {result.votes_required}")
    print(f"  Samples: {result.samples_drawn}")
```

### Option 3: Use MAKER Directly

```python
from maker_algorithm import MAKER, MAKERConfig

# Configure MAKER
config = MAKERConfig(
    k=3,  # Voting threshold
    max_output_tokens=750,
    temperature=0.1,
    model="claude-sonnet-4-20250514"
)

maker = MAKER(config)

# Define your prompt template
def my_prompt_template(state, step_num):
    system = "System prompt here..."
    user = f"User prompt for step {step_num}"
    return system, user

# Define your parser
def my_parser(response):
    # Parse the response
    action = response  # Extract action
    next_state = {}  # Extract next state
    return action, next_state

# Solve
results = maker.generate_solution(
    initial_state={"data": "initial"},
    num_steps=5,
    prompt_template=my_prompt_template,
    parser=my_parser
)
```

## Configuration Options

### MAKERConfig Parameters

```python
config = MAKERConfig(
    k=3,                    # Voting threshold
                            # Higher k = more reliable but more expensive
                            # Typical range: 2-5

    max_output_tokens=750,  # Red flag threshold
                            # Responses >4× this length are discarded
                            # Typical range: 500-1000

    temperature=0.1,        # Sampling temperature
                            # First vote uses 0.0 (greedy)
                            # Subsequent votes use this value
                            # Typical range: 0.1-0.5

    model="claude-sonnet-4-20250514"  # Claude model
                                       # Options: sonnet, opus, haiku variants
)
```

### Choosing k

Use `estimate_k_min()` to find the optimal k:

```python
from maker_algorithm import estimate_k_min

# If you know your per-step success rate (p) from testing:
p = 0.99  # 99% success rate per step
s = 1000  # Number of steps
t = 0.95  # Target: 95% probability of zero errors

k_min = estimate_k_min(p, s, t)
print(f"Use k >= {k_min}")
```

### Estimating Cost

```python
from maker_algorithm import estimate_cost

p = 0.99  # Per-step success rate
v = 0.95  # Validity rate (non-red-flagged responses)
s = 1000  # Number of steps
k = 3     # Voting threshold
c = 0.003 # Cost per call (in dollars)

total_cost = estimate_cost(p, s, k, c, v)
print(f"Estimated cost: ${total_cost:.2f}")
```

## Best Practices

### 1. Start Small
Test on a small number of steps first:
```python
# Test with 5 steps
results = task.solve(config=MAKERConfig(k=2))

# If successful, scale to 50, then 500, then 5000
```

### 2. Estimate Parameters
Before running expensive tasks, estimate p and v:
```python
from maker_algorithm import estimate_per_step_error_rate

# Create test cases
test_cases = [
    (state, expected_action, expected_next_state)
    for ...  # Your test data
]

p, v = estimate_per_step_error_rate(
    maker, test_cases, prompt_template, parser
)

print(f"Success rate: {p:.2%}")
print(f"Validity rate: {v:.2%}")
```

### 3. Use Format Checkers
Always define format checkers to catch malformed responses:
```python
def create_format_checker(self):
    return {
        "answer": r'answer\s*=\s*.+',
        "confidence": r'confidence\s*=\s*(high|medium|low)',
    }
```

### 4. Monitor Progress
Use progress callbacks to track execution:
```python
def my_progress(step, total, result):
    print(f"[{step+1}/{total}] Votes: {result.votes_required}")

results = maker.generate_solution(
    ...,
    progress_callback=my_progress
)
```

### 5. Validate Results
Override `validate_result()` to check final output:
```python
class MyTask(MAKERTask):
    def validate_result(self, results):
        # Custom validation logic
        final_answer = results[-1].action
        return self.is_valid(final_answer)
```

## Common Patterns

### Pattern 1: Iterative Calculation
```python
# Each step performs one iteration of a calculation
# Example: Compound interest over 30 years

def create_prompt_template(self):
    def prompt(state, step_num):
        year = step_num + 1
        principal = state.get("principal", 1000)
        rate = state.get("rate", 0.05)

        system = "Calculate compound interest..."
        user = f"Year {year}: Principal ${principal:.2f}, Rate {rate*100}%"
        return system, user
    return prompt
```

### Pattern 2: Text Transformation
```python
# Each step applies one transformation to text
# Example: Multi-stage text editing

def create_prompt_template(self):
    def prompt(state, step_num):
        text = state.get("text", "")
        transforms = ["simplify", "add_examples", "proofread"]

        system = "Apply text transformation..."
        user = f"Transform: {transforms[step_num]}\nText: {text}"
        return system, user
    return prompt
```

### Pattern 3: Incremental Code Building
```python
# Each step adds one component to code
# Example: Building a class incrementally

def create_prompt_template(self):
    def prompt(state, step_num):
        code_so_far = state.get("code", "")
        components = ["__init__", "add_method", "test"]

        system = "Add code component..."
        user = f"Add: {components[step_num]}\n\nCode so far:\n{code_so_far}"
        return system, user
    return prompt
```

## Troubleshooting

### Issue: Too expensive
**Solution**: Lower k, use cheaper model, or optimize your decomposition
```python
config = MAKERConfig(
    k=2,  # Lower threshold
    model="claude-haiku-4-20250514"  # Cheaper model
)
```

### Issue: Too many red flags
**Solution**: Increase max_output_tokens or improve prompts
```python
config = MAKERConfig(
    max_output_tokens=1000  # Allow longer responses
)
```

### Issue: Still getting errors
**Solution**: Increase k or improve task decomposition
```python
config = MAKERConfig(
    k=5  # More voting for higher reliability
)
```

### Issue: Votes not converging
**Solution**: Check that p > 0.5; improve prompts or use better model

## Advanced Topics

### Custom Voting Rules
Modify `do_voting()` to implement custom voting logic:
```python
class MyMAKER(MAKER):
    def do_voting(self, state, step_num, ...):
        # Custom voting logic
        # Example: Weighted voting, semantic similarity, etc.
        pass
```

### Adaptive k
Adjust k based on task difficulty:
```python
def adaptive_k(step_num, total_steps):
    # Higher k for critical steps
    if step_num < 5 or step_num > total_steps - 5:
        return 5  # More voting at boundaries
    return 3  # Standard voting elsewhere
```

### Parallel Execution
Process independent steps in parallel:
```python
# If your task has independent branches
# Run them in parallel using threading or multiprocessing
```

## Examples Repository

Check `demo_maker.py` for complete working examples of:
- Multi-digit multiplication
- Sequential reasoning
- Code generation
- Text analysis

Each demo shows best practices and common patterns.
