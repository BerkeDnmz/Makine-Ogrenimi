from PyQt5 import QtCore, QtGui, QtWidgets, uic
from PyQt5.QtWidgets import QApplication, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget
from tkinter import filedialog
import io, csv, keras, sys, random, joblib
import numpy as np
import pandas as pd
from PIL import Image
from PIL import ImageQt
from Lib import Lib, cnn
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Dropout
from kerastuner.tuners import RandomSearch
from tensorflow.keras import layers
from keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn import metrics
np.random.seed(0)

class Ui(QtWidgets.QMainWindow):
    def __init__(self):
        super(Ui, self).__init__()
        uic.loadUi('app.ui', self)
        
        self.btn_gozat.clicked.connect(self.load_file)
        self.btn_egitim.clicked.connect(self.train_model)
        self.btn_test.clicked.connect(self.test_models)
        self.btn_kaydet.clicked.connect(self.save_model)
        self.btn_tahmin.clicked.connect(self.predict_model)
        self.btn_hyper.clicked.connect(self.hyperparameter_tuning)
        self.btn_feature.clicked.connect(self.feature_selection)
        self.cb_model.addItems(["Yapay Sinir Ağı", "K Komşu", "Karar Ağacı", "Naive Bayes"])
        self.cb_model.currentIndex = 0
        
        
        self.show()
        
    def load_file(self):
        filename = filedialog.askopenfilename()
        if filename:
            with open(filename, newline='', encoding='utf-8') as csvfile:
                reader = csv.reader(csvfile)
                header = next(reader)
                self.lbl_dosya_yolu.setText(filename)
                self.table_widget.setRowCount(0)
                self.table_widget.setColumnCount(len(header))
                self.table_widget.setHorizontalHeaderLabels(header)

                for row_data in reader:
                    row_position = self.table_widget.rowCount()
                    self.table_widget.insertRow(row_position)

                    for column, data in enumerate(row_data):
                        item = QTableWidgetItem(data)
                        self.table_widget.setItem(row_position, column, item)

                
    def train_model(self):
        filename = self.lbl_dosya_yolu.text()
        if filename:
            with open(filename,'r') as f:
                reader = csv.reader(f,delimiter = ',')
                headers = next(reader)
                data = list(reader)
                data = np.array(data)[:,1:]
                data = np.array(data).astype(float)
                
                if(self.cb_veri_coklama.isChecked()):
                    for i in range(0, 10000):
                        r1 = random.randint(1, 50)
                        aug = 0
                        for i in range(0, r1):
                            aug += data[random.randint(1, 11499)]
                        aug = aug / r1
                        aug = np.array(aug).astype(int)
                        data = np.insert(data, data.shape[0], aug, axis=0)
                
                X, y = data[:, :-1], data[:, -1]
                
                data_shape = X.shape[1]
                my_patience = int(self.sb_early_stopping.text())
                epoch = int(self.sb_epoch.text())
                batch = int(self.sb_batch.text())
                is_val_checked = self.cb_validation.isChecked()
                val = float(self.sb_val.text())
                model_name = self.cb_model.currentText()
                features = int(self.sb_features.text())
                isItHoldOut = self.rb_holdout.isChecked()
                
                if(model_name=="Yapay Sinir Ağı"):
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    history = cnn.model(X, y, data_shape, my_patience, is_val_checked, val, epoch, batch)
                    
                    model = joblib.load('./temp/temp_model.pkl')
                    probs = model.predict(X_test)
                    y_pred = np.argmax(probs, axis=1)
                    cm= metrics.confusion_matrix(y_test, y_pred)
                    
                        
                    self.table_widget.setRowCount(len(history.history['accuracy']))
                    
                    if(is_val_checked):
                        self.table_widget.setColumnCount(4)
                        self.table_widget.setHorizontalHeaderLabels(["Eğitim Doğruluğu", "Eğitim Kaybı", "Doğrulama Doğruluğu", "Doğrulama kaybı"])

                        for i in range(len(history.history['accuracy'])):
                            accuracy_item = QTableWidgetItem(str(history.history['accuracy'][i]))
                            loss_item = QTableWidgetItem(str(history.history['loss'][i]))
                            val_accuracy_item = QTableWidgetItem(str(history.history.get('val_accuracy', [])[i]))
                            val_loss_item = QTableWidgetItem(str(history.history['val_loss'][i]))
                            
                            self.table_widget.setItem(i, 0, accuracy_item)
                            self.table_widget.setItem(i, 1, loss_item)
                            self.table_widget.setItem(i, 2, val_accuracy_item)
                            self.table_widget.setItem(i, 3, val_loss_item)
                            
                    else:
                        self.table_widget.setColumnCount(2)
                        self.table_widget.setHorizontalHeaderLabels(["Eğitim Doğruluğu", "Eğitim Kaybı"])

                        for i in range(len(history.history['accuracy'])):
                            accuracy_item = QTableWidgetItem(str(history.history['accuracy'][i]))
                            loss_item = QTableWidgetItem(str(history.history['loss'][i]))
                            
                            self.table_widget.setItem(i, 0, accuracy_item)
                            self.table_widget.setItem(i, 1, loss_item)
                    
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
                            img_buf.close()
                    
                    pix = QtGui.QPixmap("temp/temp.png")
                    self.lbl_confusion.setPixmap(pix)
                    self.lbl_cm1.setText("Yapay Sinir Ağı")
                    
                    results = Lib.score(cm)
                    
                    accuracy = results[0]
                    sensivity = results[1]
                    specifity = results[2]
                    
                    self.lbl_dogruluk.setText("Doğruluk: " + str(accuracy))
                    self.lbl_duyarlilik.setText("Duyarlılık: " + str(sensivity))
                    self.lbl_ozgulluk.setText("Özgüllük: " + str(specifity))
                    
                    joblib.dump(model, './temp/temp_model0.pkl')
                    
                    
                else:
                    if(model_name=="K Komşu"):
                        nn = self.sb_knn.text()
                        model = KNeighborsClassifier(n_neighbors=int(nn))
                        
                    elif(model_name=="Karar Ağacı"):
                        model = DecisionTreeClassifier(max_features=features)
                    else:
                        model = GaussianNB()
                    
                    if(isItHoldOut):
                        ts = self.sb_test.text()
                        ts = int(ts) / 100
                        cm = Lib.holdout(X, y, model, ts, 0)
                        
                    elif(self.rb_kfold.isChecked()):
                        splits = self.sb_fold.text()
                        cm = Lib.kfold(X, y, model, int(splits), 0)
                        
                    else:
                        ts = self.sb_test.text()
                        ts = int(ts) / 100
                        cm = Lib.holdout(X, y, model, ts, 0)
                        
                        splits = self.sb_fold.text()
                        cm2 = Lib.kfold(X, y, model, int(splits), 0)
                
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
                            img_buf.close()
                            
                    pix = QtGui.QPixmap("temp/temp.png")
                    self.lbl_confusion.setPixmap(pix)
                    if(self.rb_kfold.isChecked()):
                        self.lbl_cm1.setText("K fold")
                    else:
                        self.lbl_cm1.setText("Hold out")
                    
                    results = Lib.score(cm)
                    
                    accuracy = results[0]
                    sensivity = results[1]
                    specifity = results[2]
                    
                    self.lbl_dogruluk.setText("Doğruluk: " + str(accuracy))
                    self.lbl_duyarlilik.setText("Duyarlılık: " + str(sensivity))
                    self.lbl_ozgulluk.setText("Özgüllük: " + str(specifity))
                    
                    if(self.rb_ikisi_de.isChecked()):
                        fig, ax = plt.subplots(figsize = (7.5, 7.5))
                        ax.matshow(cm2, cmap=plt.cm.Blues, alpha=0.3)
                        for i in range(cm2.shape[0]):
                            for j in range(cm2.shape[1]):
                                ax.text(x=j, y=i, s=cm2[i, j], va='center', ha='center', size='xx-large')
                                plt.xlabel('Predictions', fontsize=18)
                                plt.ylabel('Actuals', fontsize=18)
                                plt.title('Confusion Matrix', fontsize=18)
                                img_buf = io.BytesIO()
                                plt.savefig(img_buf, format='png')
                                img = Image.open(img_buf)
                                img.save("temp/temp.png")
                                img_buf.close()
                                
                        pix = QtGui.QPixmap("temp/temp.png")
                        self.lbl_confusion_2.setPixmap(pix)
                        self.lbl_cm2.setText("K fold")
                        
                        results2 = Lib.score(cm2)
                        
                        accuracy2 = results2[0]
                        sensivity2 = results2[1]
                        specifity2 = results2[2]
                        
                        self.lbl_dogruluk.setText("Doğruluk için Holdout: " + str(accuracy) + " K fold: " + str(accuracy2))
                        self.lbl_duyarlilik.setText("Duyarlılık: için Holdout: " + str(sensivity) + " K fold: " + str(sensivity2))
                        self.lbl_ozgulluk.setText("Özgüllük: için Holdout: " + str(specifity) + " K fold: " + str(specifity2))
                    
                    
    def save_model(self):
        filename = filedialog.asksaveasfilename(defaultextension='.pkl')
        if filename:
            model = joblib.load('./temp/temp_model0.pkl')
            joblib.dump(model, filename)
            
    def test_models(self):
        filename = self.lbl_dosya_yolu.text()
        if filename:
            with open(filename,'r') as f:
                reader = csv.reader(f,delimiter = ',')
                headers = next(reader)
                data = list(reader)
                data = np.array(data)[:,1:]
                data = np.array(data).astype(int)
                
                if(self.cb_veri_coklama.isChecked()):
                    for i in range(0, 10000):
                        r1 = random.randint(1, 50)
                        aug = 0
                        for i in range(0, r1):
                            aug += data[random.randint(1, 11499)]
                        aug = aug / r1
                        aug = np.array(aug).astype(int)
                        data = np.insert(data, data.shape[0], aug, axis=0)
                
                X, y = data[:, :-1], data[:, -1]
                
                data_shape = X.shape[1]
                my_patience = int(self.sb_early_stopping.text())
                epoch = int(self.sb_epoch.text())
                batch = int(self.sb_batch.text())
                is_val_checked = self.cb_validation.isChecked()
                val = float(self.sb_val.text())
                nn = self.sb_knn.text()
                
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                history = cnn.model(X, y, data_shape, my_patience, is_val_checked, val, epoch, batch)
                
                model1 = joblib.load('./temp/temp_model1.pkl')
                probs = model1.predict(X_test)
                y_pred = np.argmax(probs, axis=1)
                cm1= metrics.confusion_matrix(y_test, y_pred)
                
                model2 = KNeighborsClassifier(n_neighbors=int(nn))
                model3 = DecisionTreeClassifier()
                model4 = GaussianNB()
                
                if(self.rb_holdout.isChecked()):
                    ts = self.sb_test.text()
                    ts = int(ts) / 100
                    cm2 = Lib.holdout(X, y, model2, ts, 2)
                    cm3 = Lib.holdout(X, y, model3, ts, 3)
                    cm4 = Lib.holdout(X, y, model4, ts, 4)
                    
                else:
                    splits = self.sb_fold.text()
                    cm2 = Lib.kfold(X, y, model2, int(splits), 2)
                    cm3 = Lib.kfold(X, y, model3, int(splits), 3)
                    cm4 = Lib.kfold(X, y, model4, int(splits), 4)
                    
                results1 = Lib.score(cm1)
                results2 = Lib.score(cm2)
                results3 = Lib.score(cm3)
                results4 = Lib.score(cm4)
                
                accuracy1 = results1[0]
                accuracy2 = results2[0]
                accuracy3 = results3[0]
                accuracy4 = results4[0]
                
                highest_acc = accuracy1
                best_model = "Yapay Sinir Ağı"
                
                if(highest_acc < accuracy2):
                    highest_acc = accuracy2
                    best_model = "K Komşu"
                elif(highest_acc < accuracy3):
                    highest_acc = accuracy3
                    best_model = "Karar Ağacı"
                elif(highest_acc < accuracy4):
                    highest_acc = accuracy4
                    best_model = "Naives Bayes"
                
                highest_acc = f"{highest_acc:.4f}"
                self.lbl_dogruluk.setText("Kazanan model: " + best_model + " Doğruluk: " + str(highest_acc))
                

    def predict_model(self):
        filename = filedialog.askopenfilename()
        if filename:
            with open(filename, 'r', encoding='iso-8859-9') as f:
                reader = csv.reader(f, delimiter=',')
                headers = next(reader)
                data = list(reader)
                data = np.array(data)[:, 1:]
                data = np.array(data).astype(float)
                
                X, y = data[:, :-1], data[:, -1]
                
                # Load the pre-fitted model
                model1 = joblib.load('./temp/temp_model1.pkl')
                model2 = joblib.load('./temp/temp_model2.pkl')
                model3 = joblib.load('./temp/temp_model3.pkl')
                model4 = joblib.load('./temp/temp_model4.pkl')
                
                y_probs1 = model1.predict(X)
                y_pred1 = np.argmax(y_probs1, axis=1)
                y_pred2 = model2.predict(X)
                y_pred3 = model3.predict(X)
                y_pred4 = model4.predict(X)
                
                sayac1 = 0
                sayac2 = 0
                sayac3 = 0
                sayac4 = 0
                for i in range(0, len(y)):
                    if y[i] == y_pred1[i]:
                        sayac1 += 1
                    if y[i] == y_pred2[i]:
                        sayac2 += 1
                    if y[i] == y_pred3[i]:
                        sayac3 += 1
                    if y[i] == y_pred4[i]:
                        sayac4 += 1
                        
                lst = [sayac1,sayac2,sayac3,sayac4]
                lst.sort()
                best_model = None
                best_y_pred = None
                if(lst[3]==sayac1):
                    best_model = "Yapay Sinir Ağı"
                    best_y_pred = y_pred1
                elif(lst[3]==sayac2):
                    best_model = "K Komşu"
                    best_y_pred = y_pred2
                elif(lst[3]==sayac3):
                    best_model = "Karar Ağacı"
                    best_y_pred = y_pred3
                else:
                    best_model = "Naives Bayes"
                    best_y_pred = y_pred4
                
                self.table_widget.setRowCount(len(best_y_pred))
                self.table_widget.setColumnCount(1)
                
                for row, pdata in enumerate(best_y_pred.tolist()):
                    item = QTableWidgetItem(str(pdata))
                    self.table_widget.setItem(row, 0, item)
                    
                self.lbl_skor.setText(best_model + " modelinin doğru tahmin sayısı: " + str(lst[3]) 
                                      + " Başarı oranı: " + str(lst[3]/len(best_y_pred)))

                
            
    def build_model(self,hp):
        model = keras.Sequential()

        for i in range(hp.Int('num_layers', min_value=1, max_value=5, step=1)):
            model.add(layers.Dense(units=hp.Int('units_' + str(i), min_value=36, max_value=720, step=6),
                                   activation=hp.Choice('activation_' + str(i), values=['relu', 'softmax']),
                                   kernel_initializer='he_normal'))

        model.add(layers.Dense(6, activation='softmax'))

        model.compile(optimizer=keras.optimizers.Adam(hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        return model
        
                
    def hyperparameter_tuning(self):
        filename = self.lbl_dosya_yolu.text()
        if filename:
            with open(filename,'r') as f:
                reader = csv.reader(f,delimiter = ',')
                headers = next(reader)
                data = list(reader)
                data = np.array(data)[:,1:]
                data = np.array(data).astype(float)
                X, y = data[:, :-1], data[:, -1]
                data_shape = X.shape[1]
                
                model_name = self.cb_model.currentText()
                param_grid = {}
                if(model_name=="Yapay Sinir Ağı"):
                    tuner = RandomSearch(
                        self.build_model,
                        objective='val_accuracy',
                        max_trials=5,
                        executions_per_trial=2,
                    )
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
                    
                    tuner.search(X_train, y_train, epochs=10, validation_data=(X_val, y_val))

                    best_model = tuner.get_best_models(num_models=1)[0]
                    best_hyperparameters = tuner.get_best_hyperparameters(num_trials=1)[0]
                    
                    
                    best_model.build((None, X_train.shape[1]))

                    best_model.summary()
                    #self.lbl_parametreler.setText(best_hyperparameters.values)
                    print(best_hyperparameters.values)
                    
                else:
                    if(model_name=="K Komşu"):
                        model = KNeighborsClassifier()
                        param_grid = {'n_neighbors': [1,2,3,4,5,6,7,8,9]}
                        
                    elif(model_name=="Karar Ağacı"):
                        model = DecisionTreeClassifier()
                        param_grid = {"max_depth": [3, None], "max_features": [8,16,24,32,40],
                                      "min_samples_leaf": [1,2,3,4,5,6,7,8,9], "criterion": ["gini", "entropy"]}
                    else:
                        model = GaussianNB()
                    tuning_model = GridSearchCV(model, param_grid, cv=5)
                    tuning_model.fit(X, y)
                    
                    self.lbl_skor_2.setText("Skor: {}".format(tuning_model.best_score_))
                    self.lbl_parametreler.setText("Parametreler: {}".format(tuning_model.best_params_))
                
    
    def feature_selection(self):
        filename = self.lbl_dosya_yolu.text()
        if filename:
            with open(filename,'r') as f:
                df = pd.read_csv(filename)
                data = df.select_dtypes(include='number')
                X = data.iloc[:, :-1]
                y = data.iloc[:, -1]
                
                model_name = self.cb_model.currentText()
                features = int(self.sb_features.text())
                nn = self.sb_knn.text()

                k_best = self.sb_fs.value()
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)

                if(model_name=="K Komşu"):
                    model = KNeighborsClassifier(n_neighbors=int(nn))
                elif(model_name=="Karar Ağacı"):
                    model = DecisionTreeClassifier(max_features=features)
                else:
                    model = GaussianNB()

                model.fit(X_train_scaled, y_train)
                original_accuracy = model.score(X_test_scaled, y_test)
                self.lbl_fs1.setText(f'Bütün özelliklerle doğruluk: {original_accuracy:.4f}')

                selector = SelectKBest(f_classif, k=k_best)
                X_train_selected = selector.fit_transform(X_train_scaled, y_train)
                X_test_selected = selector.transform(X_test_scaled)

                model.fit(X_train_selected, y_train)
                selected_accuracy = model.score(X_test_selected, y_test)
                self.lbl_fs2.setText(f'Sadece {k_best} özellik ile doğruluk: {selected_accuracy:.4f}')

                selected_feature_names = X.columns[selector.get_support()]
                
                self.table_widget.setRowCount(1)
                self.table_widget.setColumnCount(len(selected_feature_names.tolist()))
                
                for i, value in enumerate(selected_feature_names.tolist()):
                    item = QTableWidgetItem(value)
                    self.table_widget.setItem(0, i, item)
                
                
                
                if(self.rb_kfold.isChecked()):
                    splits = self.sb_fold.value()
                    kf = KFold(n_splits=splits, shuffle=True, random_state=42)
                    
                    original_accuracies = []
                    selected_accuracies = []
                    
                    X_scaled = scaler.fit_transform(X)

                    for train_index, test_index in kf.split(X_scaled):
                        X_train, X_test = X_scaled[train_index], X_scaled[test_index]
                        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

                        model.fit(X_train, y_train)
                        original_accuracy = model.score(X_test, y_test)
                        original_accuracies.append(original_accuracy)

                        selector = SelectKBest(f_classif, k=k_best)
                        X_train_selected = selector.fit_transform(X_train, y_train)
                        X_test_selected = selector.transform(X_test)

                        model.fit(X_train_selected, y_train)
                        selected_accuracy = model.score(X_test_selected, y_test)
                        selected_accuracies.append(selected_accuracy)

                    self.lbl_fs1.setText(f'Bütün özelliklerle doğruluk: {np.mean(original_accuracies):.4f}')
                    self.lbl_fs2.setText(f'Sadece {k_best} özellik ile doğruluk: {np.mean(selected_accuracies):.4f}')
                    
app = QtWidgets.QApplication(sys.argv)
window = Ui()
app.exec_()