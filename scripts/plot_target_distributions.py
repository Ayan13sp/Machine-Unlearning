import numpy as np
import matplotlib.pyplot as plt

def main():
    # ---------------------------------------------------------
    # DUMMY DATA FOR DISTRIBUTIONS
    # ---------------------------------------------------------
    classes = np.arange(10)
    
    # 1. Uniform Target
    uniform_probs = np.full(10, 0.1)
    
    # 2. Random Teacher (Chaotic, summing to 1.0)
    np.random.seed(42) # For reproducible "chaos"
    random_teacher_probs = np.random.uniform(0.02, 0.25, size=10)
    random_teacher_probs /= random_teacher_probs.sum() # Normalize to 1.0
    
    # 3. Retain-Only Teacher (Class 3 = 0.35, Class 8 = 0.25, rest = noise)
    retain_teacher_probs = np.random.uniform(0.02, 0.08, size=10)
    retain_teacher_probs[3] = 0.35
    retain_teacher_probs[8] = 0.25
    retain_teacher_probs /= retain_teacher_probs.sum() # Normalize to 1.0

    # ---------------------------------------------------------
    # STYLING
    # ---------------------------------------------------------
    plt.style.use("dark_background")
    
    color_uniform = "#ff003c"  # Neon Red
    color_random = "#00ffff"   # Cyan
    color_retain = "#00ff88"   # Neon Green
    
    # Create 1x3 grid
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Main super title
    fig.suptitle(
        "Target Distribution Architectures for Unlearning (MNIST)", 
        fontsize=20, 
        fontweight="bold",
        color="white",
        y=0.98
    )

    # Helper function to plot a single bar chart
    def plot_distribution(ax, probs, title, color):
        ax.bar(classes, probs, color=color, alpha=0.8, edgecolor='white', linewidth=1)
        ax.axhline(y=0.1, color='gray', linestyle='--', alpha=0.7, label='Baseline Uniform (0.1)')
        
        ax.set_title(title, fontsize=14, pad=15)
        ax.set_xlabel("Digit Classes (0-9)")
        ax.set_ylabel("Target Probability")
        
        ax.set_xticks(classes)
        ax.set_ylim(0.0, 0.6)
        
        ax.grid(axis='y', alpha=0.2)
        ax.legend()

    # ---------------------------------------------------------
    # LEFT: Uniform Target
    # ---------------------------------------------------------
    plot_distribution(
        axes[0], 
        uniform_probs, 
        "Uniform Target - Current Flaw", 
        color_uniform
    )

    # ---------------------------------------------------------
    # MIDDLE: Random Teacher
    # ---------------------------------------------------------
    plot_distribution(
        axes[1], 
        random_teacher_probs, 
        "Random Teacher - Dynamic Fix", 
        color_random
    )

    # ---------------------------------------------------------
    # RIGHT: Retain-Only Teacher
    # ---------------------------------------------------------
    plot_distribution(
        axes[2], 
        retain_teacher_probs, 
        "Retain-Only Teacher - Static Ideal", 
        color_retain
    )

    # Adjust layout and show
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    # Save the figure to disk
    plt.savefig("target_distributions.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

if __name__ == "__main__":
    main()
