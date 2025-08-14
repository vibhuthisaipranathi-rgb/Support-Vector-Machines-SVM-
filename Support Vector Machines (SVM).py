# Task 7: Support Vector Machines (SVM)
# Author: Sai Pranathi
# Tools: Scikit-learn, NumPy, Matplotlib

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load dataset (Breast Cancer dataset)
data = datasets.load_breast_cancer()
X = data.data
y = data.target

# Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split into train & test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Train SVM with linear kernel
svm_linear = SVC(kernel='linear', C=1)
svm_linear.fit(X_train, y_train)

# Predictions & Evaluation
y_pred_linear = svm_linear.predict(X_test)
print("=== Linear Kernel SVM ===")
print(confusion_matrix(y_test, y_pred_linear))
print(classification_report(y_test, y_pred_linear))

# 3. Train SVM with RBF kernel
svm_rbf = SVC(kernel='rbf', C=1, gamma=0.1)
svm_rbf.fit(X_train, y_train)

y_pred_rbf = svm_rbf.predict(X_test)
print("=== RBF Kernel SVM ===")
print(confusion_matrix(y_test, y_pred_rbf))
print(classification_report(y_test, y_pred_rbf))

# 4. Hyperparameter tuning (C and gamma)
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf']
}
grid = GridSearchCV(SVC(), param_grid, refit=True, verbose=0, cv=5)
grid.fit(X_train, y_train)

print("Best parameters found:", grid.best_params_)

# 5. Cross-validation
scores = cross_val_score(grid.best_estimator_, X, y, cv=5)
print("Cross-validation scores:", scores)
print("Average CV accuracy:", np.mean(scores))

# 6. Visualization of decision boundaries (PCA for 2D projection)
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

# Train again on reduced 2D data
svm_vis = SVC(kernel='rbf', C=grid.best_params_['C'], gamma=grid.best_params_['gamma'])
svm_vis.fit(X_reduced, y)

# Plot decision boundary
def plot_decision_boundary(clf, X, y):
    h = .02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("SVM Decision Boundary (2D PCA Projection)")
    plt.show()

plot_decision_boundary(svm_vis, X_reduced, y)