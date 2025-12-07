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

# Load the Breast Cancer dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define classifiers
classifiers = {
    'KNN': KNeighborsClassifier(n_neighbors=3),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42)
}

# Feature selection using SelectKBest with ANOVA F-statistic
k_best = 10  # Number of top features to select

for clf_name, clf in classifiers.items():
    print(f"\nResults for {clf_name}:")

    # Fit the model to the original data
    clf.fit(X_train_scaled, y_train)
    original_accuracy = clf.score(X_test_scaled, y_test)
    print(f'Accuracy with all features: {original_accuracy:.4f}')

    # Select top k features using SelectKBest
    selector = SelectKBest(f_classif, k=k_best)
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_test_selected = selector.transform(X_test_scaled)

    # Fit the model to the selected features
    clf.fit(X_train_selected, y_train)
    selected_accuracy = clf.score(X_test_selected, y_test)
    print(f'Accuracy with {k_best} selected features: {selected_accuracy:.4f}')

    # Print the names of the selected features
    selected_feature_names = X.columns[selector.get_support()]
    print(f'Selected features: {selected_feature_names.tolist()}')
