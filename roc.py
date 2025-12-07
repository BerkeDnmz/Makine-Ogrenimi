import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Generate some example data
np.random.seed(42)
X, y = np.random.rand(100, 2), np.random.randint(0, 2, 100)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define a base classifier (e.g., Decision Tree)
base_classifier = DecisionTreeClassifier(random_state=42)

# Number of base classifiers (you can adjust this parameter)
n_classifiers = 5

# Create a BaggingClassifier with ROC scoring
bagging_classifier = BaggingClassifier(base_classifier, n_estimators=n_classifiers, random_state=42)

# Fit the BaggingClassifier on the training data
bagging_classifier.fit(X_train, y_train)

# Predict probabilities on the test set
y_prob = bagging_classifier.predict_proba(X_test)[:, 1]

# Compute ROC curve and AUC for each base classifier
fpr_list = []
tpr_list = []
roc_auc_list = []

for i in range(n_classifiers):
    fpr, tpr, _ = roc_curve(y_test, bagging_classifier.estimators_[i].predict_proba(X_test)[:, 1])
    roc_auc = auc(fpr, tpr)
    
    fpr_list.append(fpr)
    tpr_list.append(tpr)
    roc_auc_list.append(roc_auc)

# Compute micro-average ROC curve and AUC
fpr_micro, tpr_micro, _ = roc_curve(y_test, y_prob)
roc_auc_micro = auc(fpr_micro, tpr_micro)

# Plot ROC curves for each base classifier
plt.figure(figsize=(10, 6))

for i in range(n_classifiers):
    plt.plot(fpr_list[i], tpr_list[i], label=f'Base Classifier {i+1} (AUC = {roc_auc_list[i]:.2f})')

# Plot micro-average ROC curve
plt.plot(fpr_micro, tpr_micro, label=f'Micro-Average ROC (AUC = {roc_auc_micro:.2f})', linestyle='--', color='black')

# Plot the random guess line
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Bagging Example')
plt.legend()
plt.show()
