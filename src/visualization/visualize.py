import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_correlation_heatmap(data):
    plt.figure(figsize=(10, 6))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap", fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_actual_vs_predicted(y_true, y_pred):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_true, y=y_pred)

    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

    plt.xlabel("Actual Admit Chance", fontsize=12)
    plt.ylabel("Predicted Admit Chance", fontsize=12)
    plt.title("Actual vs Predicted Admit Chance", fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_admit_chance_distribution(data):
    plt.figure(figsize=(8, 6))
    sns.histplot(data=data, x="Admit_Chance", kde=True, bins=20)
    plt.title("Distribution of Admit Chance", fontsize=16)
    plt.xlabel("Admit Chance")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


def plot_gre_toefl_by_chance(data):
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        data["GRE_Score"],
        data["TOEFL_Score"],
        c=data["Admit_Chance"],
        cmap="viridis",
        alpha=0.8
    )
    plt.colorbar(scatter, label="Admit Chance")
    plt.title("GRE vs TOEFL Colored by Admit Chance", fontsize=16)
    plt.xlabel("GRE Score")
    plt.ylabel("TOEFL Score")
    plt.tight_layout()
    plt.show()


def plot_gre_cgpa_by_chance(data):
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        data["GRE_Score"],
        data["CGPA"],
        c=data["Admit_Chance"],
        cmap="viridis",
        alpha=0.8
    )
    plt.colorbar(scatter, label="Admit Chance")
    plt.title("GRE vs CGPA Colored by Admit Chance", fontsize=16)
    plt.xlabel("GRE Score")
    plt.ylabel("CGPA")
    plt.tight_layout()
    plt.show()