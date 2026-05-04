import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import LabelEncoder

os.makedirs("figures", exist_ok=True)

# 1. LOAD & MERGE

dfs = {
    "group":   pd.read_csv("aion_dataset/group_activities.csv"),
    "network": pd.read_csv("aion_dataset/network_measures.csv"),
    "actions": pd.read_csv("aion_dataset/player_actions.csv"),
    "social":  pd.read_csv("aion_dataset/social_interaction_diversity.csv"),
    "info":    pd.read_csv("aion_dataset/player_information.csv"),
}

# Drop duplicate Type columns before merging; keep only from first df
base = dfs["info"]
for key in ["group", "network", "actions", "social"]:
    other = dfs[key].drop(columns=["Type"], errors="ignore")
    base = base.merge(other, on=["Actor", "A_Acc"], how="inner")

df = base.drop(columns=["Actor", "A_Acc"])

# 2. ENCODE TARGET

le = LabelEncoder()
df["Type"] = le.fit_transform(df["Type"])   # Bot=0, Human=1
print("Classes:", le.classes_)              # confirm mapping
print(f"Dataset shape: {df.shape}")
print(f"Bot: {(df['Type']==0).sum()}  Human: {(df['Type']==1).sum()}\n")

X = df.drop(columns=["Type"])
y = df["Type"]

# 3. TRAIN / TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 4. DECISION TREE

dt = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)
dt.fit(X_train, y_train)

y_pred  = dt.predict(X_test)
y_proba = dt.predict_proba(X_test)[:, 0]

# 5. CLASSIFICATION REPORT

print("=" * 55)
print("CLASSIFICATION REPORT")
print("=" * 55)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# 6. FIGURE 1: CLASS DISTRIBUTION

fig, ax = plt.subplots(figsize=(5, 4))
counts = y.value_counts().sort_index()
bars = ax.bar(le.classes_, counts.values, color=["#d62728", "#1f77b4"], edgecolor="black", width=0.5)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
            f"{count:,}\n({count/len(y)*100:.1f}%)", ha="center", va="bottom", fontsize=10)
ax.set_title("Class Distribution: Human vs. Bot", fontweight="bold")
ax.set_ylabel("Number of Players")
ax.set_ylim(0, counts.max() * 1.18)
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("figures/fig1_class_distribution.png", dpi=150)
plt.close()
print("Saved fig1_class_distribution.png")

# 7. FIGURE 2: CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/fig2_confusion_matrix.png", dpi=150)
plt.close()
print("Saved fig2_confusion_matrix.png")

# 8. FIGURE 3: TOP-20 FEATURE IMPORTANCES

importances = pd.Series(dt.feature_importances_, index=X.columns).sort_values(ascending=False)
top20 = importances.head(20)

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#d62728" if i < 5 else "#1f77b4" for i in range(len(top20))]
top20[::-1].plot(kind="barh", ax=ax, color=colors[::-1], edgecolor="black")
ax.set_title("Top 20 Feature Importances (Decision Tree)", fontweight="bold")
ax.set_xlabel("Gini Importance")
ax.grid(axis="x", linestyle="--", alpha=0.5)
red_patch  = mpatches.Patch(color="#d62728", label="Top 5 features")
blue_patch = mpatches.Patch(color="#1f77b4", label="Features 6–20")
ax.legend(handles=[red_patch, blue_patch], loc="lower right")
plt.tight_layout()
plt.savefig("figures/fig3_feature_importance.png", dpi=150)
plt.close()
print("Saved fig3_feature_importance.png")

# 9. FIGURE 4: DECISION TREE VISUALIZATION (top 4 levels)

fig, ax = plt.subplots(figsize=(22, 8))
plot_tree(
    dt, max_depth=4, feature_names=X.columns.tolist(),
    class_names=le.classes_, filled=True, rounded=True,
    impurity=False, proportion=False, ax=ax, fontsize=7
)
ax.set_title("Decision Tree Structure (Max Depth Shown: 4)", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig("figures/fig4_decision_tree.png", dpi=120)
plt.close()
print("Saved fig4_decision_tree.png")

# 10. FIGURE 5: ROC CURVE

fpr, tpr, _ = roc_curve(y_test, y_proba, pos_label=0)   # Bot is positive class
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(fpr, tpr, color="#d62728", lw=2, label=f"Decision Tree (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve (Bot Class)", fontweight="bold")
ax.legend(loc="lower right")
ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("figures/fig5_roc_curve.png", dpi=150)
plt.close()
print("Saved fig5_roc_curve.png")

# 11. FIGURE 6: PRECISION-RECALL CURVE

precision, recall, _ = precision_recall_curve(y_test, y_proba, pos_label=0)
avg_prec = average_precision_score(y_test, y_proba, pos_label=0)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(recall, precision, color="#1f77b4", lw=2, label=f"AP = {avg_prec:.3f}")
ax.axhline(y=(y_test == 0).mean(), color="k", linestyle="--", lw=1, label="Baseline (random)")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve (Bot Class)", fontweight="bold")
ax.legend(loc="upper right")
ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("figures/fig6_precision_recall.png", dpi=150)
plt.close()
print("Saved fig6_precision_recall.png")

# 12. FIGURE 7: BOX PLOTS: TOP 6 FEATURES BY CLASS

top6 = importances.head(6).index.tolist()
df_plot = X[top6].copy()
df_plot["Type"] = le.inverse_transform(y)

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
axes = axes.flatten()
palette = {"Bot": "#d62728", "Human": "#1f77b4"}

for i, feat in enumerate(top6):
    # Clip extreme outliers for readability (beyond 99th percentile)
    cap = df_plot[feat].quantile(0.99)
    data_clipped = df_plot[[feat, "Type"]].copy()
    data_clipped[feat] = data_clipped[feat].clip(upper=cap)
    sns.boxplot(data=data_clipped, x="Type", y=feat, ax=axes[i],
                palette=palette, order=["Bot", "Human"], width=0.5,
                flierprops=dict(marker=".", markersize=2, alpha=0.3))
    axes[i].set_title(feat, fontweight="bold", fontsize=9)
    axes[i].set_xlabel("")
    axes[i].set_ylabel("")
    axes[i].grid(axis="y", linestyle="--", alpha=0.4)

fig.suptitle("Feature Distributions: Bot vs. Human (Top 6 Features, clipped at 99th pct)",
             fontweight="bold", fontsize=11)
plt.tight_layout()
plt.savefig("figures/fig7_feature_boxplots.png", dpi=150)
plt.close()
print("Saved fig7_feature_boxplots.png")

# 13. PRINT TOP DECISION RULES

print("\n" + "=" * 55)
print("TOP-LEVEL DECISION RULES (depth ≤ 3)")
print("=" * 55)
print(export_text(dt, feature_names=X.columns.tolist(), max_depth=3))

print("\nTop 10 most important features:")
print(importances.head(10).to_string())
