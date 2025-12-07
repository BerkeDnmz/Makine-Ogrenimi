import numpy as np
import io, joblib
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score
np.random.seed(0)

def holdout(X, y, model, ts, i):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=ts, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    joblib.dump(model, './temp/temp_model'+str(i)+'.pkl')
    
    cm= metrics.confusion_matrix(y_test, y_pred)
    return cm
            
def kfold(X, y, model, splits, i):
    kf = KFold(n_splits=splits, shuffle=True, random_state=42)
    models = []
    #k_folds = KFold(n_splits = splits)
    #y_pred = cross_val_predict(model, X, y, cv=k_folds)
    
    for train_index, test_index in kf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        my_model = model
        my_model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = model.score(X_test, y_test)
        cm = metrics.confusion_matrix(y_test, y_pred)
        models.append((model, accuracy, cm))

    best_model, best_accuracy, best_cm = max(models, key=lambda x: x[1])

    
    joblib.dump(best_model, './temp/temp_model'+str(i)+'.pkl')
    
    #cm= metrics.confusion_matrix(y, y_pred)
    return best_cm
    
    
def confusion_matrix(cm):
    fig, ax = plt.subplots(figsize = (7.5, 7.5))
    ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.3)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(x=j, y=i, s=cm[i, j], va='center', ha='center', size='xx-large')
    plt.xlabel('Predictions', fontsize=18)
    plt.ylabel('Actuals', fontsize=18)
    plt.title('Confusion Matrix', fontsize=18)
    
    img_buf = io.BytesIO()
    plt.savefig(img_buf, format='png')
    img = Image.open(img_buf)
    img.save("temp/temp.png")
    img.show()
    img_buf.close()
    return img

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
                    
    TP = score[0]
    FN = score[1]
    FP = score[2]
    TN = score[3]
    
    accuracy = (TP + TN) / (TP + FN + FP + TN) * 100
    sensivity = TP / (TP + FN) * 100
    specifity = TN / (FP + TN) * 100
    
    results = [accuracy, sensivity, specifity]
    return results
