import matplotlib.pyplot as plt

def main():
    # ---------------------------------------------------------
    # THEORETICAL DATA: Random Teacher Target
    # ---------------------------------------------------------
    lambda_weights = [1, 5, 10, 20, 50]
    
    retain_acc = [0.99, 0.99, 0.98, 0.97, 0.95]
    forget_acc = [0.96, 0.55, 0.15, 0.11, 0.10]
    l2_drift = [4, 12, 18, 21, 23]
    mia_score = [-0.04, -0.01, 0.02, -0.01, 0.00]

    # ---------------------------------------------------------
    # STYLING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    
    # Colors
    color_retain = "#00ffff" # Cyan
    color_forget = "#ff003c" # Neon Red
    color_drift = "#ffff00"  # Yellow
    color_mia = "#ff00ff"    # Magenta

    # Create 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Main super title
    fig.suptitle(
        "Ablation Study: Random Teacher Target vs. Unlearning Efficacy", 
        fontsize=18, 
        fontweight="bold",
        color="white",
        y=0.95
    )

    # ---------------------------------------------------------
    # TOP-LEFT: Accuracy Trade-off
    # ---------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.plot(lambda_weights, retain_acc, marker='o', linewidth=2, color=color_retain, label='Retain Accuracy')
    ax1.plot(lambda_weights, forget_acc, marker='s', linewidth=2, color=color_forget, label='Forget Accuracy')
    ax1.set_xscale('log')
    ax1.set_ylim(0.0, 1.1)
    ax1.set_title("Accuracy Trade-off", fontsize=14)
    ax1.set_xlabel("λforget Weight (log scale)")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, alpha=0.2)
    ax1.legend()

    # ---------------------------------------------------------
    # TOP-RIGHT: Parameter Drift
    # ---------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.plot(lambda_weights, l2_drift, marker='D', linewidth=2, color=color_drift, label='L2 Drift')
    ax2.set_xscale('log')
    ax2.set_title("Parameter Drift", fontsize=14)
    ax2.set_xlabel("λforget Weight (log scale)")
    ax2.set_ylabel("L2 Drift from Baseline")
    ax2.grid(True, alpha=0.2)
    ax2.legend()

    # ---------------------------------------------------------
    # BOTTOM-LEFT: Membership Inference Score
    # ---------------------------------------------------------
    ax3 = axes[1, 0]
    ax3.plot(lambda_weights, mia_score, marker='^', linewidth=2, color=color_mia, label='MIA Score')
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.7, label='Ideal (0)')
    ax3.set_xscale('log')
    ax3.set_title("Membership Inference Score", fontsize=14)
    ax3.set_xlabel("λforget Weight (log scale)")
    ax3.set_ylabel("MIA Δ Confidence")
    ax3.grid(True, alpha=0.2)
    ax3.legend()

    # ---------------------------------------------------------
    # BOTTOM-RIGHT: Empty (Clean layout)
    # ---------------------------------------------------------
    axes[1, 1].axis('off')

    # Adjust layout and show
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    
    # Save and display
    plt.savefig("random_teacher_ablation.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

if __name__ == "__main__":
    main()
