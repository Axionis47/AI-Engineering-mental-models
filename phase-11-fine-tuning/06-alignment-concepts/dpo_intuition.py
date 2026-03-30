"""
DPO Intuition: Direct Preference Optimization Explained

WHY THIS EXISTS:
RLHF (Reinforcement Learning from Human Feedback) works but is complex:
you need a separate reward model, PPO training, and careful hyperparameter
tuning. DPO achieves the same result with a single training step and no
reward model. This module explains the math.

THE PROBLEM:
RLHF pipeline has three stages:
1. SFT the base model
2. Train a reward model on preferences
3. Use PPO to optimize the policy against the reward model
Each stage can fail, and the interaction between them is fragile.

THE SOLUTION:
DPO shows that the optimal RLHF policy can be extracted directly from
preference data in a single supervised learning step. No reward model,
no RL, no instability.

RUN THIS:
    python dpo_intuition.py

OBSERVE:
- DPO loss function in numpy
- How it pushes chosen probability up and rejected probability down
- Comparison with RLHF pipeline complexity
- Beta parameter controls alignment strength
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np


# ── The DPO Math ─────────────────────────────────────────────────────

def explain_dpo_theory():
    """Walk through the DPO derivation step by step."""
    print("=" * 70)
    print("PART 1: From RLHF to DPO -- The Key Insight")
    print("=" * 70)

    print("""
  THE RLHF PIPELINE:

  Step 1: Supervised Fine-Tuning (SFT)
    base_model --> SFT on instruction data --> policy_sft

  Step 2: Reward Model Training
    Collect preference pairs: (prompt, chosen, rejected)
    Train reward model: R(prompt, response) --> scalar score

  Step 3: PPO Optimization
    Maximize: E[R(prompt, response)] - beta * KL(policy || policy_sft)
    This is RL -- unstable, expensive, hard to tune

  THE DPO INSIGHT:

  The reward function R and the optimal policy are mathematically linked:

    R(x, y) = beta * log(policy(y|x) / policy_sft(y|x)) + beta * log(Z(x))

  Where Z(x) is a partition function that cancels out in the preference loss.

  This means we can SKIP the reward model and optimize directly:

    L_DPO = -log(sigmoid(beta * (log(policy(y_w|x)/ref(y_w|x))
                                - log(policy(y_l|x)/ref(y_l|x)))))

  Where y_w = chosen response, y_l = rejected response, ref = SFT model.

  In plain English:
  - Increase the probability of chosen responses
  - Decrease the probability of rejected responses
  - But do not deviate too far from the reference model (controlled by beta)
""")


def demonstrate_dpo_loss():
    """Compute and visualize the DPO loss in numpy."""
    print("=" * 70)
    print("PART 2: DPO Loss Function in NumPy")
    print("=" * 70)

    # Simulate log probabilities
    np.random.seed(42)

    # Log probability of chosen response under policy and reference
    # Higher = model thinks this response is more likely
    log_pi_chosen = np.array([-2.5, -3.0, -2.0, -4.0, -1.5])
    log_ref_chosen = np.array([-3.0, -3.0, -2.5, -3.5, -2.0])

    # Log probability of rejected response
    log_pi_rejected = np.array([-3.5, -2.5, -3.0, -3.0, -3.0])
    log_ref_rejected = np.array([-3.0, -3.0, -3.0, -3.0, -3.0])

    print("\n  Simulated log-probabilities for 5 preference pairs:\n")
    print(f"  {'Pair':<6} {'log pi(chosen)':<16} {'log ref(chosen)':<16} {'log pi(reject)':<16} {'log ref(reject)':<16}")
    print(f"  {'-'*6} {'-'*16} {'-'*16} {'-'*16} {'-'*16}")
    for i in range(5):
        print(f"  {i+1:<6} {log_pi_chosen[i]:<16.2f} {log_ref_chosen[i]:<16.2f} {log_pi_rejected[i]:<16.2f} {log_ref_rejected[i]:<16.2f}")

    # DPO loss computation
    beta_values = [0.1, 0.5, 1.0, 2.0, 5.0]

    print(f"\n  DPO Loss at different beta values:")
    print(f"\n  {'Beta':<8} {'Avg Loss':<12} {'Pair Losses':<50} {'Interpretation'}")
    print(f"  {'-'*8} {'-'*12} {'-'*50} {'-'*30}")

    loss_results = {}
    for beta in beta_values:
        # Log-ratio of chosen
        log_ratio_chosen = log_pi_chosen - log_ref_chosen
        # Log-ratio of rejected
        log_ratio_rejected = log_pi_rejected - log_ref_rejected
        # DPO margin
        margin = beta * (log_ratio_chosen - log_ratio_rejected)
        # Loss per pair
        pair_losses = -np.log(1 / (1 + np.exp(-margin)))
        avg_loss = np.mean(pair_losses)

        if beta <= 0.1:
            interp = "Very weak alignment"
        elif beta <= 0.5:
            interp = "Mild alignment pressure"
        elif beta <= 1.0:
            interp = "Standard alignment"
        elif beta <= 2.0:
            interp = "Strong alignment"
        else:
            interp = "Very strong (risk of over-alignment)"

        pair_str = ", ".join(f"{l:.3f}" for l in pair_losses)
        print(f"  {beta:<8.1f} {avg_loss:<12.4f} [{pair_str}]{'':<10} {interp}")
        loss_results[str(beta)] = float(avg_loss)

    return loss_results


def demonstrate_gradient_direction():
    """Show which direction DPO gradients push."""
    print("\n" + "=" * 70)
    print("PART 3: What DPO Gradients Do")
    print("=" * 70)

    np.random.seed(42)
    beta = 1.0

    # Initial log-probs (before DPO training)
    log_pi_chosen_init = -3.0
    log_pi_rejected_init = -3.0
    log_ref_chosen = -3.0
    log_ref_rejected = -3.0

    print(f"\n  Before DPO training (policy = reference):")
    print(f"    log pi(chosen)  = {log_pi_chosen_init:.2f}")
    print(f"    log pi(rejected) = {log_pi_rejected_init:.2f}")
    print(f"    Margin = 0.00 (no preference)")

    # Simulate gradient steps
    lr = 0.1
    log_pi_chosen = log_pi_chosen_init
    log_pi_rejected = log_pi_rejected_init

    print(f"\n  Simulating DPO gradient steps (lr={lr}, beta={beta}):\n")
    print(f"  {'Step':<6} {'log pi(chosen)':<16} {'log pi(reject)':<16} {'Margin':<10} {'Loss':<10}")
    print(f"  {'-'*6} {'-'*16} {'-'*16} {'-'*10} {'-'*10}")

    for step in range(20):
        # Compute margin and loss
        log_ratio_chosen = log_pi_chosen - log_ref_chosen
        log_ratio_rejected = log_pi_rejected - log_ref_rejected
        margin = beta * (log_ratio_chosen - log_ratio_rejected)
        loss = -np.log(1 / (1 + np.exp(-margin)))

        if step % 4 == 0 or step == 19:
            print(f"  {step:<6} {log_pi_chosen:<16.4f} {log_pi_rejected:<16.4f} {margin:<10.4f} {loss:<10.4f}")

        # Gradient: pushes chosen up, rejected down
        sigmoid_neg_margin = 1 / (1 + np.exp(margin))
        grad_chosen = -beta * sigmoid_neg_margin  # negative = increase chosen prob
        grad_rejected = beta * sigmoid_neg_margin  # positive = decrease rejected prob

        # Update
        log_pi_chosen -= lr * grad_chosen
        log_pi_rejected -= lr * grad_rejected

    print(f"""
  After DPO training:
    log pi(chosen)   went from {log_pi_chosen_init:.2f} to {log_pi_chosen:.2f} (INCREASED)
    log pi(rejected) went from {log_pi_rejected_init:.2f} to {log_pi_rejected:.2f} (DECREASED)

  The model now assigns higher probability to chosen responses
  and lower probability to rejected responses. That is alignment!
""")


def compare_rlhf_vs_dpo():
    """Side-by-side comparison of RLHF and DPO."""
    print("=" * 70)
    print("PART 4: RLHF vs DPO -- Side by Side")
    print("=" * 70)

    comparison = [
        ("Training stages",      "3 (SFT + RM + PPO)",     "2 (SFT + DPO)"),
        ("Reward model needed",  "Yes (separate model)",     "No"),
        ("RL algorithm",         "PPO (complex)",            "None (supervised)"),
        ("Stability",            "Fragile (RL instability)", "Stable (standard loss)"),
        ("Hyperparameters",      "Many (PPO + RM + KL)",     "Few (beta, lr)"),
        ("Memory",               "2 models in memory",       "2 models in memory"),
        ("Compute cost",         "High (RL rollouts)",       "Moderate (supervised)"),
        ("Quality",              "State-of-the-art",         "Comparable to RLHF"),
        ("Implementation",       "Complex (500+ lines)",     "Simple (100 lines)"),
        ("Debugging",            "Hard (RL dynamics)",       "Easy (just a loss)"),
    ]

    print(f"\n  {'Aspect':<25} {'RLHF':<30} {'DPO':<30}")
    print(f"  {'-'*25} {'-'*30} {'-'*30}")
    for aspect, rlhf, dpo in comparison:
        print(f"  {aspect:<25} {rlhf:<30} {dpo:<30}")

    print("""
  WHEN TO USE EACH:

  DPO:
  - You have clear preference data (chosen/rejected pairs)
  - You want simplicity and stability
  - Your preference signal is binary (A > B)
  - Most production use cases

  RLHF:
  - You need fine-grained reward shaping
  - Your reward function is complex (not just pairwise)
  - You are building a frontier model at scale
  - You have the engineering resources for PPO

  PRACTICAL RECOMMENDATION:
  Start with DPO. It is simpler, more stable, and achieves
  comparable results in most cases. Only move to RLHF if DPO
  hits a quality ceiling you cannot solve with better data.

  --> Next: Run alignment_demo.py to see alignment in action.
""")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    """Run all DPO demonstrations."""
    explain_dpo_theory()
    loss_results = demonstrate_dpo_loss()
    demonstrate_gradient_direction()
    compare_rlhf_vs_dpo()

    # Save
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    output = {
        "dpo_loss_by_beta": loss_results,
        "key_insight": "DPO eliminates the reward model by deriving the optimal policy directly from preference data",
        "recommended_beta": "0.1-0.5 for most use cases",
    }

    with open(results_dir / "dpo_intuition.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {results_dir / 'dpo_intuition.json'}")


if __name__ == "__main__":
    main()
