import numpy as np
import matplotlib.pyplot as plt
import csv
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score
np.random.seed(0)

path = r"Epileptic Seizure Recognition.csv"
with open(path,'r') as f:
   reader = csv.reader(f,delimiter = ',')
   headers = next(reader)
   data = list(reader)
   data = np.array(data)[:,1:]
   data = np.array(data).astype(float)
   X, y = data[:, :-1], data[:, -1]
   model = KNeighborsClassifier(n_neighbors=5)
   estimator_range = [30, 60, 90, 120, 150, 178]

def holdout(X, y, model):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    confusion_matrix(y_test, y_pred)
            
def kfold(X, y, model, splits):
    k_folds = KFold(n_splits = splits)
    y_pred = cross_val_predict(model, X, y, cv=k_folds)
    
    confusion_matrix(y, y_pred)
    
def bagging(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scores = []
    for n_estimators in estimator_range:
        clf = BaggingClassifier(n_estimators = n_estimators, random_state = 22)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        scores.append(accuracy_score(y_true = y_test, y_pred = y_pred))
        print(n_estimators)

        
        #oob_model = BaggingClassifier(n_estimators = 12, oob_score = True,random_state = 22)
        #oob_model.fit(X_train, y_train)

    plt.figure(figsize=(9,6))
    plt.plot(estimator_range, scores)
    
    # Adjust labels and font (to make visable)
    plt.xlabel("n_estimators", fontsize = 18)
    plt.ylabel("score", fontsize = 18)
    plt.tick_params(labelsize = 16)
    
    # Visualize plot
    plt.show()
    
def confusion_matrix(y_actual, y_pred):
    cm= metrics.confusion_matrix(y_actual, y_pred)
    print(score(cm))
    fig, ax = plt.subplots(figsize = (7.5, 7.5))
    ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.3)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(x=j, y=i, s=cm[i, j], va='center', ha='center', size='xx-large')
    plt.xlabel('Predictions', fontsize=18)
    plt.ylabel('Actuals', fontsize=18)
    plt.title('Confusion Matrix', fontsize=18)
    plt.show()
    
def score(cm):
    score = [0,0,0,0] #TP, FN, FP, TN
    length = len(score)
    for x in range(0, length):
        for i in range(0, length):
            for j in range(0, length):
                if(x==i==j):
                    score[0] += cm[i][j] #TP
                elif(x==j):
                    score[1] += cm[i][j] #FN
                elif(x==i):
                    score[2] += cm[i][j] #FP
                else:
                    score[3] += cm[i][j] #TN
    return score
    
#holdout(X, y, model)
kfold(X, y, model, 5)
#bagging(X, y)