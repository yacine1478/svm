
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, ConfusionMatrixDisplay)

# 1. Data -------------------------------------------------------------
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)

# 2. Model + hyperparameter tuning -------------------------------------
pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC())])
param_grid = {
    "svm__kernel": ["linear", "rbf"],
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.01, 0.001],
}
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)
best = grid.best_estimator_
print("Best params:", grid.best_params_)
print("CV F1: %.3f" % grid.best_score_)

# 3. Evaluation --------------------------------------------------------
y_pred = best.predict(X_test)
scores = best.decision_function(X_test)  # signed distance-like score
print("\n", classification_report(y_test, y_pred, target_names=data.target_names))
print("ROC AUC: %.3f" % roc_auc_score(y_test, scores))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                       display_labels=data.target_names).plot()
plt.title("Confusion matrix")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Decision analysis -------------------------------------------------
svm = best.named_steps["svm"]
print("\nSupport vectors per class:", svm.n_support_,
      "of", len(X_train), "training samples")

# Samples inside the margin (|score| < 1) are the "uncertain" decisions
uncertain = np.abs(scores) < 1
print("Test samples inside margin: %d / %d" % (uncertain.sum(), len(scores)))

# Misclassified samples and how confident the SVM was about them
wrong = np.where(y_pred != y_test)[0]
for i in wrong:
    print(f"  Misclassified idx={i}: true={y_test[i]}, "
          f"pred={y_pred[i]}, score={scores[i]:.2f}")

plt.hist(scores[y_test == 0], bins=20, alpha=0.6, label="malignant")
plt.hist(scores[y_test == 1], bins=20, alpha=0.6, label="benign")
plt.axvline(0, color="k"); plt.axvline(-1, color="k", ls="--"); plt.axvline(1, color="k", ls="--")
plt.xlabel("decision_function score"); plt.legend(); plt.title("Decision scores (dashed = margin)")
plt.savefig("decision_scores.png", dpi=150, bbox_inches="tight")
plt.close()

# 5. Feature importance -----------------------------------------------
if svm.kernel == "linear":
    coefs = svm.coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:10]
    print("\nTop linear coefficients:")
    for i in order:
        print(f"  {data.feature_names[i]:<25} {coefs[i]:+.3f}")

perm = permutation_importance(best, X_test, y_test, n_repeats=20,
                              random_state=42, scoring="f1")
order = np.argsort(perm.importances_mean)[::-1][:10]
print("\nTop permutation importances:")
for i in order:
    print(f"  {data.feature_names[i]:<25} {perm.importances_mean[i]:.3f} "
          f"+/- {perm.importances_std[i]:.3f}")

# 6. 2D decision boundary (PCA projection) ----------------------------
# Refit the best config on 2 PCA components purely for visualization.
vis = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=2)),
    ("svm", SVC(**{k.replace("svm__", ""): v
                   for k, v in grid.best_params_.items()})),
]).fit(X_train, y_train)

Z_train = vis[:-1].transform(X_train)
xx, yy = np.meshgrid(
    np.linspace(Z_train[:, 0].min() - 1, Z_train[:, 0].max() + 1, 300),
    np.linspace(Z_train[:, 1].min() - 1, Z_train[:, 1].max() + 1, 300))
zz = vis.named_steps["svm"].decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.contourf(xx, yy, zz, levels=[-100, 0, 100], alpha=0.2, colors=["tab:red", "tab:blue"])
plt.contour(xx, yy, zz, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
plt.scatter(Z_train[:, 0], Z_train[:, 1], c=y_train, cmap="coolwarm", s=15, edgecolor="k", linewidth=0.2)
sv = vis.named_steps["svm"].support_vectors_
plt.scatter(sv[:, 0], sv[:, 1], s=80, facecolors="none", edgecolors="k", label="support vectors")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.legend(); plt.title("SVM decision boundary (PCA 2D)")
plt.savefig("decision_boundary.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: confusion_matrix.png, decision_scores.png, decision_boundary.png")
