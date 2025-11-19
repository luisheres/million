#!/usr/bin/env python3
"""
MAKER Algorithm Demonstration

This script demonstrates the MAKER algorithm on various tasks:
1. Simple calculation with voting
2. Multi-step reasoning problem
3. Code generation task

Run with: python demo_maker.py
"""

import os
import sys
from maker_algorithm import MAKER, MAKERConfig
from maker_task_interface import (
    SequentialReasoningTask,
    CodeGenerationTask,
    solve_math_problem,
    generate_code
)


def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*80)
    print(f" {title}")
    print("="*80 + "\n")


def print_result(step_num, result):
    """Print a formatted result"""
    print(f"  Step {step_num}:")
    print(f"    Result: {result.action}")
    print(f"    Votes required: {result.votes_required}")
    print(f"    Total samples: {result.samples_drawn}")
    print()


def demo_1_simple_calculation():
    """Demo 1: Simple multi-digit multiplication with voting"""
    print_header("DEMO 1: Multi-digit Multiplication with Voting")

    from test_multiplication import simple_multiplication_task

    print("Task: Calculate 123 × 456 using MAKER voting\n")
    print("This demonstrates:")
    print("  - First-to-ahead-by-k voting (k=3)")
    print("  - Red-flagging of malformed responses")
    print("  - Error correction through consensus\n")

    answer, votes = simple_multiplication_task("123", "456")

    expected = str(123 * 456)
    print(f"\n{'─'*80}")
    print(f"  ✓ Correct!" if answer == expected else f"  ✗ Incorrect")
    print(f"  Answer: {answer}")
    print(f"  Expected: {expected}")
    print(f"  Votes required: {votes}")
    print(f"{'─'*80}")


def demo_2_sequential_reasoning():
    """Demo 2: Multi-step reasoning problem"""
    print_header("DEMO 2: Multi-step Sequential Reasoning")

    print("Task: Solve a word problem with multiple reasoning steps\n")
    print("This demonstrates:")
    print("  - Maximal Agentic Decomposition (one step per agent)")
    print("  - Sequential state passing between steps")
    print("  - Building complex solutions from simple steps\n")

    task = SequentialReasoningTask(
        task_description="""
        A bakery sells cupcakes for $3 each. On Monday, they sold 45 cupcakes.
        On Tuesday, they sold 30% more than Monday. On Wednesday, they sold
        the average of Monday and Tuesday's sales. What was the total revenue
        for these three days?
        """,
        num_steps=4,
        step_instructions=[
            "Calculate Monday's revenue",
            "Calculate Tuesday's sales and revenue",
            "Calculate Wednesday's sales and revenue",
            "Calculate the total revenue for all three days"
        ]
    )

    print("Solving with MAKER...\n")
    results = task.solve(config=MAKERConfig(k=2, temperature=0.2))

    print("\n" + "─"*80)
    print("Results:")
    for i, result in enumerate(results):
        print_result(i + 1, result)

    print("─"*80)
    print(f"Final Answer: {results[-1].action}")
    print(f"Total votes across all steps: {sum(r.votes_required for r in results)}")
    print(f"Total samples drawn: {sum(r.samples_drawn for r in results)}")


def demo_3_code_generation():
    """Demo 3: Step-by-step code generation"""
    print_header("DEMO 3: Code Generation with MAKER")

    print("Task: Generate a palindrome checker function\n")
    print("This demonstrates:")
    print("  - Breaking code generation into multiple steps")
    print("  - Voting on code solutions")
    print("  - Building complex code incrementally\n")

    task = CodeGenerationTask(
        specification="""
        Create a Python function that checks if a string is a palindrome.
        The function should:
        1. Ignore case
        2. Ignore spaces and punctuation
        3. Return True for palindromes, False otherwise
        Include test cases.
        """,
        language="python",
        num_functions=2  # Main function + tests
    )

    print("Generating code with MAKER...\n")
    results = task.solve(config=MAKERConfig(k=2, temperature=0.3))

    print("\n" + "─"*80)
    print("Generated Code:\n")

    for i, result in enumerate(results):
        print(f"# Step {i+1}: {result.next_state.get('description', 'Code')}")
        print(result.action)
        print(f"\n# Votes: {result.votes_required}, Samples: {result.samples_drawn}\n")

    print("─"*80)


def demo_4_custom_analysis():
    """Demo 4: Custom analysis task"""
    print_header("DEMO 4: Custom Text Analysis")

    print("Task: Analyze a passage of text step by step\n")
    print("This demonstrates:")
    print("  - Creating custom tasks with MAKERTask interface")
    print("  - Multi-step analysis workflow")
    print("  - Context passing between steps\n")

    from maker_task_interface import solve_analysis_task

    text_to_analyze = """
    The quick brown fox jumps over the lazy dog. This pangram contains
    every letter of the alphabet. It has been used for testing typewriters
    and computer keyboards since the late 1800s.
    """

    results = solve_analysis_task(
        task="Analyze the given text",
        steps=[
            "Count the number of words and sentences",
            "Identify any special properties of this text",
            "Determine the historical significance mentioned"
        ],
        context={"text": text_to_analyze.strip()}
    )

    print("\n" + "─"*80)
    print("Analysis Results:")
    for i, result in enumerate(results):
        print_result(i + 1, result)

    print("─"*80)


def run_all_demos():
    """Run all demonstration examples"""
    print("\n")
    print("╔" + "="*78 + "╗")
    print("║" + " "*78 + "║")
    print("║" + "  MAKER Algorithm Demonstration".center(78) + "║")
    print("║" + "  Maximal Agentic decomposition, first-to-ahead-by-K Error correction".center(78) + "║")
    print("║" + "  and Red-flagging".center(78) + "║")
    print("║" + " "*78 + "║")
    print("╚" + "="*78 + "╝")

    demos = [
        ("1", "Simple Calculation", demo_1_simple_calculation),
        ("2", "Sequential Reasoning", demo_2_sequential_reasoning),
        ("3", "Code Generation", demo_3_code_generation),
        ("4", "Custom Analysis", demo_4_custom_analysis),
    ]

    print("\nAvailable demos:")
    for num, name, _ in demos:
        print(f"  {num}. {name}")
    print("  all. Run all demos")
    print("  q. Quit")

    choice = input("\nSelect demo (1-4, all, or q): ").strip().lower()

    if choice == 'q':
        print("Goodbye!")
        return

    if choice == 'all':
        for num, name, demo_func in demos:
            try:
                demo_func()
                input("\nPress Enter to continue to next demo...")
            except KeyboardInterrupt:
                print("\n\nDemo interrupted by user.")
                return
            except Exception as e:
                print(f"\n❌ Demo failed with error: {e}")
                import traceback
                traceback.print_exc()
                response = input("\nContinue to next demo? (y/n): ")
                if response.lower() != 'y':
                    return
    else:
        demo_dict = {num: func for num, _, func in demos}
        if choice in demo_dict:
            try:
                demo_dict[choice]()
            except Exception as e:
                print(f"\n❌ Demo failed with error: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"Invalid choice: {choice}")


def check_requirements():
    """Check if all requirements are met"""
    # Check API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("❌ ERROR: ANTHROPIC_API_KEY environment variable not set")
        print("\nPlease set your Anthropic API key:")
        print("  export ANTHROPIC_API_KEY='your-key-here'")
        print("\nOr set it in your Python script:")
        print("  os.environ['ANTHROPIC_API_KEY'] = 'your-key-here'")
        return False

    # Check imports
    try:
        import anthropic
    except ImportError:
        print("❌ ERROR: anthropic package not installed")
        print("\nPlease install it:")
        print("  pip install anthropic")
        return False

    return True


def main():
    """Main entry point"""
    if not check_requirements():
        sys.exit(1)

    try:
        run_all_demos()
    except KeyboardInterrupt:
        print("\n\nExiting...")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "="*80)
    print("Thank you for trying MAKER!")
    print("For more information, see README.md")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
