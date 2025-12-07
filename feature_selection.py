import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score

# Load the iris dataset as an example
iris = load_iris()
X, y = iris.data, iris.target

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a base decision tree classifier
base_classifier = DecisionTreeClassifier(random_state=42)

# Create a bagging classifier with feature selection
bagging_classifier = BaggingClassifier(
    base_classifier,
    n_estimators=50,  # Number of base classifiers (trees)
    max_samples=0.8,  # Fraction of samples to use for training each base classifier
    max_features=1.0,  # Fraction of features to use for training each base classifier
    bootstrap=True,  # Use bootstrap samples
    random_state=42
)

# Fit the bagging classifier on the training data
bagging_classifier.fit(X_train, y_train)

# Make predictions on the test data
y_pred = bagging_classifier.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

# Extract feature importance from the base classifier
feature_importances = np.mean([
    tree.feature_importances_ for tree in bagging_classifier.estimators_
], axis=0)

# Use feature selection with a threshold (e.g., median) on feature importances
sfm = SelectFromModel(base_classifier, threshold=np.median(feature_importances))
sfm.fit(X_train, y_train)

# Print selected features
selected_features = np.where(sfm.get_support())[0]
print(f"Selected features: {selected_features}")
