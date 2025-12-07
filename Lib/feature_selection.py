import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score


def fs(model, X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    #base_classifier = DecisionTreeClassifier(random_state=42)
    base_classifier = model

    bagging_classifier = BaggingClassifier(
        base_classifier,
        n_estimators=50,  # Number of base classifiers (trees)
        max_samples=0.8,  # Fraction of samples to use for training each base classifier
        max_features=1.0,  # Fraction of features to use for training each base classifier
        bootstrap=True,  # Use bootstrap samples
        random_state=42
        )

    bagging_classifier.fit(X_train, y_train)
    y_pred = bagging_classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")

    feature_importances = np.mean([
        tree.feature_importances_ for tree in bagging_classifier.estimators_
        ], axis=0)

    sfm = SelectFromModel(base_classifier, threshold=np.median(feature_importances))
    sfm.fit(X_train, y_train)

    selected_features = np.where(sfm.get_support())[0]
    print(f"Selected features: {selected_features}")
