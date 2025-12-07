import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Create a synthetic imbalanced dataset
X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, weights=[0.95, 0.05], random_state=42)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the base classifier (Decision Tree in this case)
base_classifier = DecisionTreeClassifier(random_state=42)

# Define the under-sampling and over-sampling strategies
under_sampler = RandomUnderSampler(sampling_strategy=0.1, random_state=42)  # Adjust the sampling_strategy value
over_sampler = RandomOverSampler(sampling_strategy=0.6, random_state=42)  # Adjust the sampling_strategy value

# Create the bagging classifier with under-oversampling
bagging_classifier = BaggingClassifier(base_classifier,
                                       n_estimators=10,
                                       random_state=42)

# Create a pipeline with under-oversampling and bagging
pipeline = make_pipeline(under_sampler, over_sampler, bagging_classifier)

# Fit the pipeline on the training data
pipeline.fit(X_train, y_train)

# Make predictions on the test set
y_pred = pipeline.predict(X_test)

# Evaluate the performance
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy}')
