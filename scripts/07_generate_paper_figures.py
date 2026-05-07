"""Generate architecture diagrams for reports."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

# Output directory for architecture diagrams
DIAGRAMS_DIR = Path(__file__).parent.parent / "reports" / "figures" / "diagrams"
DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)


def create_system_architecture_diagram():
    """Create the federated learning system architecture diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Colors
    server_color = "#3498db"  # Blue
    client_color = "#2ecc71"  # Green
    data_color = "#f39c12"  # Orange
    arrow_color = "#7f8c8d"  # Gray

    # Central Server (top center)
    server_box = FancyBboxPatch(
        (4.5, 6),
        3,
        1.2,
        boxstyle="round,pad=0.05",
        facecolor=server_color,
        edgecolor="black",
        linewidth=2,
    )
    ax.add_patch(server_box)
    ax.text(
        6,
        6.6,
        "Central Server",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="white",
    )

    # Server functions
    ax.text(
        6,
        5.5,
        "Global Model Aggregation",
        ha="center",
        va="center",
        fontsize=9,
        style="italic",
    )

    # Client positions (arranged in a semi-circle at bottom)
    client_positions = [
        (1.5, 1.5),  # Client 1
        (3.5, 0.8),  # Client 2
        (6, 0.5),  # Client 3
        (8.5, 0.8),  # Client 4
        (10.5, 1.5),  # Client 5
    ]

    # Draw clients
    for i, (x, y) in enumerate(client_positions, 1):
        # Client box
        client_box = FancyBboxPatch(
            (x - 0.9, y),
            1.8,
            1.0,
            boxstyle="round,pad=0.03",
            facecolor=client_color,
            edgecolor="black",
            linewidth=1.5,
        )
        ax.add_patch(client_box)
        ax.text(
            x,
            y + 0.6,
            f"Client {i}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="white",
        )
        ax.text(
            x,
            y + 0.25,
            f"Hospital {i}",
            ha="center",
            va="center",
            fontsize=8,
            color="white",
        )

        # Local data icon (small database shape below client)
        data_box = FancyBboxPatch(
            (x - 0.5, y - 0.8),
            1.0,
            0.5,
            boxstyle="round,pad=0.02",
            facecolor=data_color,
            edgecolor="black",
            linewidth=1,
        )
        ax.add_patch(data_box)
        ax.text(
            x,
            y - 0.55,
            "Local Data",
            ha="center",
            va="center",
            fontsize=7,
            color="white",
        )

        # Bidirectional arrows to server
        # Upward arrow (send weights)
        ax.annotate(
            "",
            xy=(6, 6),
            xytext=(x, y + 1.0),
            arrowprops=dict(
                arrowstyle="->", color="#e74c3c", lw=1.5, connectionstyle="arc3,rad=0.1"
            ),
        )
        # Downward arrow (receive global model)
        ax.annotate(
            "",
            xy=(x, y + 1.0),
            xytext=(6, 6),
            arrowprops=dict(
                arrowstyle="->",
                color="#9b59b6",
                lw=1.5,
                connectionstyle="arc3,rad=-0.1",
            ),
        )

    # Legend
    legend_elements = [
        mpatches.Patch(
            facecolor=server_color, edgecolor="black", label="Central Server"
        ),
        mpatches.Patch(
            facecolor=client_color, edgecolor="black", label="Federated Clients"
        ),
        mpatches.Patch(
            facecolor=data_color, edgecolor="black", label="Local Patient Data"
        ),
        plt.Line2D([0], [0], color="#e74c3c", linewidth=2, label="Send Local Weights"),
        plt.Line2D(
            [0], [0], color="#9b59b6", linewidth=2, label="Receive Global Model"
        ),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.9)

    # Title
    ax.text(
        6,
        7.5,
        "FedThyroid: Federated Learning System Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )

    # Key annotations
    ax.text(
        11.5,
        4,
        "Privacy:\nRaw data never\nleaves hospitals",
        ha="center",
        va="center",
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )

    plt.tight_layout()
    output_path = DIAGRAMS_DIR / "system_architecture.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(
        DIAGRAMS_DIR / "system_architecture.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close()
    print(f"Created: {output_path}")


def create_mlp_architecture_diagram():
    """Create the MLP neural network architecture diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Layer configurations
    layers = [
        {
            "name": "Input\nLayer",
            "neurons": 21,
            "display": 5,
            "x": 2,
            "color": "#3498db",
        },
        {
            "name": "Hidden\nLayer 1",
            "neurons": 128,
            "display": 6,
            "x": 5.5,
            "color": "#2ecc71",
        },
        {
            "name": "Hidden\nLayer 2",
            "neurons": 64,
            "display": 5,
            "x": 9,
            "color": "#2ecc71",
        },
        {
            "name": "Output\nLayer",
            "neurons": 3,
            "display": 3,
            "x": 12.5,
            "color": "#e74c3c",
        },
    ]

    neuron_radius = 0.25
    layer_positions = []

    for layer in layers:
        n_display = layer["display"]
        x = layer["x"]

        # Calculate y positions for neurons
        if layer["neurons"] == layer["display"]:
            # Show all neurons
            spacing = 1.0
            y_start = 4 - (n_display - 1) * spacing / 2
            y_positions = [y_start + i * spacing for i in range(n_display)]
            show_dots = False
        else:
            # Show subset with dots in middle
            spacing = 1.0
            top_neurons = n_display // 2
            bottom_neurons = n_display - top_neurons

            y_positions = []
            # Top neurons
            for i in range(top_neurons):
                y_positions.append(6.5 - i * spacing)
            # Bottom neurons
            for i in range(bottom_neurons):
                y_positions.append(1.5 + i * spacing)

            show_dots = True

        # Draw neurons
        neuron_circles = []
        for y in y_positions:
            circle = Circle(
                (x, y),
                neuron_radius,
                facecolor=layer["color"],
                edgecolor="black",
                linewidth=1.5,
                zorder=10,
            )
            ax.add_patch(circle)
            neuron_circles.append((x, y))

        # Add dots for hidden layers
        if show_dots:
            ax.text(x, 4, "⋮", ha="center", va="center", fontsize=20, fontweight="bold")

        layer_positions.append(
            {"x": x, "y_positions": y_positions, "color": layer["color"]}
        )

        # Layer label
        ax.text(
            x,
            0.3,
            layer["name"],
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
        ax.text(
            x,
            -0.2,
            f"({layer['neurons']} neurons)",
            ha="center",
            va="center",
            fontsize=8,
            style="italic",
        )

    # Draw connections between layers (sample connections to avoid clutter)
    for i in range(len(layer_positions) - 1):
        from_layer = layer_positions[i]
        to_layer = layer_positions[i + 1]

        # Draw subset of connections
        for y1 in from_layer["y_positions"]:
            for y2 in to_layer["y_positions"]:
                ax.plot(
                    [from_layer["x"] + neuron_radius, to_layer["x"] - neuron_radius],
                    [y1, y2],
                    color="black",
                    alpha=1,
                    linewidth=0.5,
                    zorder=1,
                )

    # Add activation function labels
    ax.text(
        3.75,
        7.2,
        "ReLU + Dropout (0.3)",
        ha="center",
        va="center",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="lightyellow", edgecolor="orange"),
    )
    ax.annotate(
        "",
        xy=(5.5, 6.8),
        xytext=(3.75, 7.0),
        arrowprops=dict(arrowstyle="->", color="orange", lw=1.5),
    )

    ax.text(
        7.25,
        7.2,
        "ReLU + Dropout (0.3)",
        ha="center",
        va="center",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="lightyellow", edgecolor="orange"),
    )
    ax.annotate(
        "",
        xy=(9, 6.8),
        xytext=(7.25, 7.0),
        arrowprops=dict(arrowstyle="->", color="orange", lw=1.5),
    )

    ax.text(
        10.75,
        7.2,
        "Softmax",
        ha="center",
        va="center",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="lightcyan", edgecolor="blue"),
    )
    ax.annotate(
        "",
        xy=(12.5, 5.3),
        xytext=(10.75, 7.0),
        arrowprops=dict(arrowstyle="->", color="blue", lw=1.5),
    )

    # Input feature labels
    input_labels = ["Feature 1", "Feature 2", "...", "Feature 20", "Feature 21"]
    layer_positions[0]["y_positions"].sort(reverse=True)
    for i, (_, y) in enumerate([(2, yp) for yp in layer_positions[0]["y_positions"]]):
        ax.text(0.5, y, input_labels[i], ha="center", va="center", fontsize=8)

    # Output class labels
    output_labels = ["Normal", "Hypothyroid", "Hyperthyroid"]
    output_ys = layer_positions[-1]["y_positions"]
    for i, y in enumerate(output_ys):
        ax.text(
            13.7,
            y,
            output_labels[i],
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    # Title
    ax.text(
        7,
        8.2,
        "MLP Architecture: 21 → 128 → 64 → 3",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
    )

    # Legend
    legend_elements = [
        mpatches.Patch(
            facecolor="#3498db", edgecolor="black", label="Input Layer (21 features)"
        ),
        mpatches.Patch(
            facecolor="#2ecc71", edgecolor="black", label="Hidden Layers (128, 64)"
        ),
        mpatches.Patch(
            facecolor="#e74c3c", edgecolor="black", label="Output Layer (3 classes)"
        ),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    output_path = DIAGRAMS_DIR / "mlp_architecture.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(
        DIAGRAMS_DIR / "mlp_architecture.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close()
    print(f"Created: {output_path}")


def create_training_convergence_figure():
    """Create training convergence plot with accuracy and loss."""
    # Training data from the actual experiments
    rounds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

    # Based on actual training results
    accuracy = [
        84.97,
        92.26,
        93.23,
        94.34,
        95.90,
        95.58,
        96.23,
        96.16,
        96.42,
        96.29,
        96.81,
        96.61,
        96.68,
        96.42,
        96.55,
        97.20,
        96.55,
        97.01,
        97.01,
        97.40,
    ]

    test_loss = [
        0.410,
        0.257,
        0.215,
        0.195,
        0.164,
        0.159,
        0.147,
        0.152,
        0.141,
        0.140,
        0.135,
        0.130,
        0.127,
        0.131,
        0.125,
        0.119,
        0.124,
        0.113,
        0.115,
        0.112,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Plot 1: Accuracy
    ax1.plot(
        rounds, accuracy, "b-o", linewidth=2, markersize=6, label="Global Test Accuracy"
    )
    ax1.axhline(y=95, color="green", linestyle="--", alpha=0.7, label="95% threshold")
    ax1.fill_between(rounds, accuracy, alpha=0.2)
    ax1.set_xlabel("Communication Round", fontsize=11)
    ax1.set_ylabel("Accuracy (%)", fontsize=11)
    ax1.set_title("(a) Global Model Accuracy", fontsize=12, fontweight="bold")
    ax1.set_xlim(1, 20)
    ax1.set_ylim(80, 100)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")

    # Annotate key points
    ax1.annotate(
        f"95% at round 5",
        xy=(5, 95.90),
        xytext=(7, 88),
        arrowprops=dict(arrowstyle="->", color="green"),
        fontsize=9,
        color="green",
    )
    ax1.annotate(
        f"Final: 97.40%",
        xy=(20, 97.40),
        xytext=(16, 92),
        arrowprops=dict(arrowstyle="->", color="blue"),
        fontsize=9,
        color="blue",
        fontweight="bold",
    )

    # Plot 2: Loss
    ax2.plot(
        rounds, test_loss, "r-s", linewidth=2, markersize=6, label="Global Test Loss"
    )
    ax2.fill_between(rounds, test_loss, alpha=0.2, color="red")
    ax2.set_xlabel("Communication Round", fontsize=11)
    ax2.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax2.set_title("(b) Global Model Loss", fontsize=12, fontweight="bold")
    ax2.set_xlim(1, 20)
    ax2.set_ylim(0, 0.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    # Annotate
    ax2.annotate(
        f"Final: 0.112",
        xy=(20, 0.112),
        xytext=(16, 0.25),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=9,
        color="red",
        fontweight="bold",
    )

    plt.suptitle(
        "Federated Learning Training Convergence Over 20 Rounds",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    output_path = DIAGRAMS_DIR / "training_convergence.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(
        DIAGRAMS_DIR / "training_convergence.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close()
    print(f"Created: {output_path}")


def create_model_comparison_figure():
    """Create bar chart comparing model performances."""
    models = ["Logistic\nRegression", "Random\nForest", "SVM", "Federated\nMLP"]
    accuracy = [93.69, 98.96, 94.66, 97.40]
    f1_scores = [80.08, 96.34, 82.52, 89.95]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2,
        accuracy,
        width,
        label="Accuracy (%)",
        color="#3498db",
        edgecolor="black",
    )
    bars2 = ax.bar(
        x + width / 2,
        f1_scores,
        width,
        label="F1-Score (%)",
        color="#2ecc71",
        edgecolor="black",
    )

    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(
        "Model Performance Comparison: Centralized vs Federated",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    add_labels(bars1)
    add_labels(bars2)

    # Highlight federated model
    ax.axvspan(
        2.5, 3.5, alpha=0.15, color="green", label="Federated (Privacy-Preserving)"
    )
    ax.axvspan(-0.5, 2.5, alpha=0.08, color="red", label="Centralized (No Privacy)")

    # Add text annotations
    ax.text(
        1,
        102.5,
        "Centralized Models",
        ha="left",
        fontsize=9,
        style="italic",
        color="darkred",
    )
    ax.text(
        3,
        102.5,
        "Federated Model",
        ha="center",
        fontsize=9,
        style="italic",
        color="darkgreen",
    )

    plt.tight_layout()

    output_path = DIAGRAMS_DIR / "model_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(
        DIAGRAMS_DIR / "model_comparison.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close()
    print(f"Created: {output_path}")


def create_client_performance_figure():
    """Create bar chart showing per-client performance."""
    clients = ["Client 1", "Client 2", "Client 3", "Client 4", "Client 5"]
    accuracy = [97.73, 96.43, 97.39, 97.72, 97.72]
    samples = [308, 308, 307, 307, 307]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Accuracy per client
    colors = ["#3498db", "#2ecc71", "#9b59b6", "#e74c3c", "#f39c12"]
    bars = ax1.bar(clients, accuracy, color=colors, edgecolor="black", linewidth=1.5)
    ax1.axhline(
        y=97.40,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Global Average (97.40%)",
    )
    ax1.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax1.set_title("(a) Per-Client Test Accuracy", fontsize=12, fontweight="bold")
    ax1.set_ylim(95, 99)
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar, acc in zip(bars, accuracy):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Plot 2: Variance analysis
    local_only_acc = [93.56, 93.56, 93.56, 93.56, 93.56]  # Average local-only LR
    local_only_std = 2.48

    x = np.arange(len(clients))
    width = 0.35

    bars1 = ax2.bar(
        x - width / 2,
        accuracy,
        width,
        label="Federated Model",
        color="#2ecc71",
        edgecolor="black",
    )
    bars2 = ax2.bar(
        x + width / 2,
        local_only_acc,
        width,
        label="Local-Only Avg",
        color="#e74c3c",
        edgecolor="black",
        alpha=0.7,
    )

    # Add error bars for local-only
    ax2.errorbar(
        x + width / 2,
        local_only_acc,
        yerr=local_only_std,
        fmt="none",
        ecolor="black",
        capsize=5,
        capthick=2,
    )

    ax2.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax2.set_title(
        "(b) Federated vs Local-Only Performance", fontsize=12, fontweight="bold"
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(clients, fontsize=9)
    ax2.set_ylim(88, 100)
    ax2.legend(loc="lower right")
    ax2.grid(axis="y", alpha=0.3)

    # Annotations
    ax2.annotate(
        "Federated: Low variance (0.52%)",
        xy=(2, 97.4),
        xytext=(2, 99),
        ha="center",
        fontsize=9,
        color="green",
        fontweight="bold",
    )
    ax2.annotate(
        "Local-only: High variance (2.48%)",
        xy=(2, 93.5),
        xytext=(2, 98.5),
        ha="center",
        fontsize=9,
        color="red",
        fontweight="bold",
    )

    plt.suptitle(
        "Client-Level Performance Analysis", fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    output_path = DIAGRAMS_DIR / "client_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(
        DIAGRAMS_DIR / "client_performance.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close()
    print(f"Created: {output_path}")


if __name__ == "__main__":
    print("Generating report diagrams...")
    print("-" * 50)

    create_system_architecture_diagram()
    create_mlp_architecture_diagram()
    create_training_convergence_figure()
    create_model_comparison_figure()
    create_client_performance_figure()

    print("-" * 50)
    print(f"All figures saved to: {DIAGRAMS_DIR}")
