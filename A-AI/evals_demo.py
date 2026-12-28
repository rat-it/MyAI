import sys
import numpy as np
import matplotlib.pyplot as plt

try:
    import ollama
except ImportError:
    print("FATAL: The 'ollama' package is required. Install it using: pip install ollama")
    sys.exit(1)

def generate_eval_explanation():
    """Uses a local Ollama model to explain LLM evaluations."""
    print("\n" + "="*70)
    print("1. LLM EXPLANATION: EVALS (IMPORTANCE, USE CASES, DOWNSIDES)")
    print("="*70)
    print("Querying local Ollama model for theoretical details...\n")
    
    prompt = (
        "Briefly explain the concept of LLM Evaluations (Evals). "
        "Highlight why they are important, provide 3 use cases (like Benchmarking), "
        "and mention 3 downsides (like LLM-as-a-judge position bias). Keep it structured."
    )
    
    try:
        # Utilizing a small local model. Ensure you have pulled it: ollama pull llama3.2:1b
        response = ollama.generate(model='llama3.2:1b', prompt=prompt)
        print(response['response'])
    except Exception as e:
        print(f"✗ Error connecting to Ollama: {e}")
        print("Please ensure the Ollama daemon is running and a model is pulled.")

def visualize_eval_metrics():
    """Uses Matplotlib to visually demonstrate how Evals are tracked and their downsides."""
    print("\n" + "="*70)
    print("2. VISUALIZATION: LLM EVALUATION METRICS & BIASES")
    print("="*70)
    print("Generating charts to visualize Evaluation data...")
    
    # Create a figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # --- Chart 1: Offline Evaluation (Model Benchmarking) ---
    # Comparing two models across standard evaluation metrics
    metrics =
    model_a_scores = [0.88, 0.85, 0.90, 0.10]
    model_b_scores = [0.75, 0.92, 0.80, 0.05]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes.bar(x - width/2, model_a_scores, width, label='Model A (Local)', color='#4C72B0')
    axes.bar(x + width/2, model_b_scores, width, label='Model B (Cloud)', color='#55A868')
    axes.set_ylabel('Score (0.0 to 1.0)')
    axes.set_title('1. Benchmarking: Model Comparison')
    axes.set_xticks(x)
    axes.set_xticklabels(metrics, rotation=15)
    axes.legend()
    axes.grid(axis='y', linestyle='--', alpha=0.7)

    # --- Chart 2: Regression Testing over Versions ---
    # Tracking Hallucination rates across application updates
    versions = ['v1.0', 'v1.1', 'v1.2', 'v2.0 (New Prompt)']
    hallucination_rate = [0.15, 0.12, 0.14, 0.04] # Dropped significantly in v2.0
    
    axes.[1]plot(versions, hallucination_rate, marker='o', linewidth=2, color='#C44E52')
    axes.[1]set_ylabel('Hallucination Rate (%)')
    axes.[1]set_title('2. Regression: Tracking Hallucinations')
    axes.[1]grid(True, linestyle='--', alpha=0.7)
    
    # Annotate the significant drop
    axes.[1]annotate('Prompt Optimized', 
                     xy=(3, 0.04), xytext=(2, 0.08),
                     arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

    # --- Chart 3: The Downside - LLM-as-a-Judge Position Bias ---
    # Showing how the SAME answer gets scored differently based on prompt position
    positions = ['Presented 1st', 'Presented 2nd']
    # If Answer A is presented first, the judge gives it a 9. If presented second, it gets a 7.
    answer_a_scores = [9.0, 7.2]
    answer_b_scores = [6.5, 8.8]
    
    x_pos = np.arange(len(positions))
    
    axes.[2]bar(x_pos - width/2, answer_a_scores, width, label='Score for Answer A', color='#8172B3')
    axes.[2]bar(x_pos + width/2, answer_b_scores, width, label='Score for Answer B', color='#E1812C')
    axes.[2]set_ylabel('Judge Score (Out of 10)')
    axes.[2]set_title('3. Downside: Position Bias in LLM Judges')
    axes.[2]set_xticks(x_pos)
    axes.[2]set_xticklabels(positions)
    axes.[2]legend()
    axes.[2]grid(axis='y', linestyle='--', alpha=0.7)

    # Adjust layout and render
    plt.tight_layout()
    print("✓ Charts generated successfully. A new window should open displaying the graphs!")
    plt.show()

def main():
    # Step 1: Explain the concepts dynamically using the local LLM
    generate_eval_explanation()
    
    # Step 2: Show the visual evaluation metrics and biases
    visualize_eval_metrics()

if __name__ == "__main__":
    main()