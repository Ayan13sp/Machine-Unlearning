import csv
import os
import matplotlib.pyplot as plt

def main():
    # ---------------------------------------------------------
    # DATA: Dynamically load from latest run logs
    # ---------------------------------------------------------
    rounds = []
    retain_acc = []
    test_acc = []
    forget_acc = []
    l2_drift = []
    mia_score = []

    log_path = "outputs/logs/metrics.csv"
    if not os.path.exists(log_path):
        print(f"Error: Could not find {log_path}. Make sure you've run the unlearning pipeline first!")
        return

    with open(log_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rounds.append(int(row["round"]))
            retain_acc.append(float(row["retain_acc"]))
            test_acc.append(float(row["test_acc"]))
            forget_acc.append(float(row["forget_acc"]))
            l2_drift.append(float(row["drift_from_baseline"]))
            mia_score.append(float(row["mia_score"]))

    # ---------------------------------------------------------
    # STYLING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    
    # Colors
    color_retain = "#00ff88"  # Neon Green
    color_test = "#00aaff"    # Neon Blue
    color_forget = "#ff003c"  # Neon Red
    color_drift = "#ffff00"   # Yellow
    color_mia = "#ff00ff"     # Magenta

    # Create 1x3 grid
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Main super title
    fig.suptitle(
        "Sequential Unlearning — Random Teacher Architecture", 
        fontsize=18, 
        fontweight="bold",
        color="white",
        y=0.98
    )

    # ---------------------------------------------------------
    # LEFT: Accuracy Degradation
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(rounds, retain_acc, marker='o', linewidth=2, color=color_retain, label='Retain Acc')
    ax1.plot(rounds, test_acc, marker='^', linewidth=2, linestyle=':', color=color_test, label='Test Acc')
    ax1.plot(rounds, forget_acc, marker='s', linewidth=2, linestyle='--', color=color_forget, label='Forget Acc')
    ax1.set_ylim(0.0, 1.1)
    ax1.set_title("Accuracy Degradation", fontsize=14)
    ax1.set_xlabel("Unlearning Round")
    ax1.set_ylabel("Accuracy")
    ax1.set_xticks(rounds)
    ax1.grid(True, alpha=0.2)
    ax1.legend()

    # ---------------------------------------------------------
    # MIDDLE: Parameter Drift
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(rounds, l2_drift, marker='D', linewidth=2, color=color_drift, label='L2 Drift')
    ax2.fill_between(rounds, 0, l2_drift, alpha=0.15, color=color_drift)
    ax2.set_title("Parameter Drift from Baseline", fontsize=14)
    ax2.set_xlabel("Unlearning Round")
    ax2.set_ylabel("L2 Drift")
    ax2.set_xticks(rounds)
    ax2.grid(True, alpha=0.2)
    ax2.legend()

    # ---------------------------------------------------------
    # RIGHT: Membership Inference Score
    # ---------------------------------------------------------
    ax3 = axes[2]
    ax3.plot(rounds, mia_score, marker='p', linewidth=2, color=color_mia, label='MIA Score')
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.7, label='Ideal (0)')
    ax3.set_title("Membership Inference Score", fontsize=14)
    ax3.set_xlabel("Unlearning Round")
    ax3.set_ylabel("MIA Δ Confidence")
    ax3.set_xticks(rounds)
    ax3.grid(True, alpha=0.2)
    ax3.legend()

    # Adjust layout and show
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    # Save the figure to disk so it can be viewed easily
    plt.savefig("sequential_metrics.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

if __name__ == "__main__":
    main()
