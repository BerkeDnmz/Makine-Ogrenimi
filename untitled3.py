# Import necessary libraries
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import KFold

# Load the Breast Cancer dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Define classifiers
classifiers = {
    'KNN': KNeighborsClassifier(n_neighbors=3),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42)
}

# Feature selection using SelectKBest with ANOVA F-statistic
k_best = 10  # Number of top features to select

# Initialize k-fold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for clf_name, clf in classifiers.items():
    print(f"\nResults for {clf_name}:")
    
    original_accuracies = []
    selected_accuracies = []

    for train_index, test_index in kf.split(X_scaled):
        X_train, X_test = X_scaled[train_index], X_scaled[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        # Fit the model to the original data
        clf.fit(X_train, y_train)
        original_accuracy = clf.score(X_test, y_test)
        original_accuracies.append(original_accuracy)

        # Select top k features using SelectKBest
        selector = SelectKBest(f_classif, k=k_best)
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)

        # Fit the model to the selected features
        clf.fit(X_train_selected, y_train)
        selected_accuracy = clf.score(X_test_selected, y_test)
        selected_accuracies.append(selected_accuracy)

    # Print average accuracies
    print(f'Average accuracy with all features: {np.mean(original_accuracies):.4f}')
    print(f'Average accuracy with {k_best} selected features: {np.mean(selected_accuracies):.4f}')
