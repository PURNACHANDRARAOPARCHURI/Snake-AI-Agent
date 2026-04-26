# NEW
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

def plot_all(scores, mean_scores, losses, epsilons):
    pass  

def plot_final(scores, mean_scores, losses, epsilons):
    episodes = list(range(len(scores)))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Snake DQN — Final Training Results (0 to 800 Episodes)", fontsize=14)

    axes[0,0].plot(episodes, scores, alpha=0.35, color="steelblue", label="Score")
    axes[0,0].plot(episodes, mean_scores, linewidth=2, color="navy", label="Mean Score")
    axes[0,0].set_title("Scores"); axes[0,0].set_xlabel("Episode")
    axes[0,0].set_xlim(0, 800); axes[0,0].legend()

    if losses:
        axes[0,1].plot(losses, color="darkorange", linewidth=1, alpha=0.6, label="Loss")
        axes[0,1].set_title("Loss"); axes[0,1].set_xlabel("Train Step"); axes[0,1].legend()

    axes[1,0].plot(episodes, epsilons, color="green", label="Epsilon")
    axes[1,0].set_title("Epsilon"); axes[1,0].set_xlabel("Episode")
    axes[1,0].set_xlim(0, 800); axes[1,0].set_ylim(0, 1.05); axes[1,0].legend()

    axes[1,1].hist(scores, bins=30, color="slateblue", edgecolor="white")
    axes[1,1].axvline(sum(scores)/len(scores), color="red", linestyle="--",
    label=f"Mean={sum(scores)/len(scores):.1f}")
    axes[1,1].set_title("Score Distribution"); axes[1,1].set_xlabel("Score"); axes[1,1].legend()

    plt.tight_layout()
    plt.savefig("training_metrics_final.png", dpi=120)
    plt.close()
    print("Final graph saved -> training_metrics_final.png")