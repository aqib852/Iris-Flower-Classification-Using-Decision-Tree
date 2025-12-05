# ---- Import Libraries ----
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# ---- Load Dataset ----
iris = load_iris()
X = iris.data
y = iris.target

# ---- Split Data ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ---- Train Model ----
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# ---- Predict ----
y_pred = model.predict(X_test)

# ---- Accuracy ----
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))

# ---- Visualize the Tree ----
plt.figure(figsize=(12, 8))
plot_tree(model, filled=True, feature_names=iris.feature_names, class_names=iris.target_names)
plt.show()
