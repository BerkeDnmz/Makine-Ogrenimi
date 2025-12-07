import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Generate a synthetic dataset
X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Number of base classifiers (decision trees) in the ensemble
n_classifiers = 10

# Initialize an empty list to store individual classifiers
classifiers = []

# Bagging loop
for _ in range(n_classifiers):
    # Create a base classifier (Decision Tree in this case)
    base_classifier = DecisionTreeClassifier()

    # Apply PCA for dimensionality reduction
    pca = PCA(n_components=10)  # You can adjust the number of components
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # Apply t-SNE for further dimensionality reduction
    tsne = TSNE(n_components=2)  # You can adjust the number of components
    X_train_tsne = tsne.fit_transform(X_train_pca)
    #X_test_tsne = tsne.transform(X_test_pca)
    X_test_tsne = tsne.fit_transform(X_test_pca)

    # Fit the base classifier on the t-SNE transformed data
    base_classifier.fit(X_train_tsne, y_train)

    # Append the classifier to the list
    classifiers.append(base_classifier)

# Make predictions on the test set using each base classifier
predictions = np.array([classifier.predict(X_test_tsne) for classifier in classifiers])

# Use majority voting to get the final ensemble prediction
ensemble_predictions = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)

# Calculate accuracy
accuracy = accuracy_score(y_test, ensemble_predictions)
print(f'Ensemble Accuracy: {accuracy}')

# Visualize the t-SNE embeddings of the data
plt.scatter(X_test_tsne[:, 0], X_test_tsne[:, 1], c=ensemble_predictions, cmap='viridis')
plt.title('Ensemble t-SNE Embedding')
plt.show()
