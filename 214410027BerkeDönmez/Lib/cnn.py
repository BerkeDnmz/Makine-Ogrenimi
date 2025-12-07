#Libraries to import:
import numpy as np
import matplotlib.pyplot as plt
import keras, joblib
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn import metrics
np.random.seed(0)

def model(X_train, y_train, data_shape, my_patience, is_val_checked, val, epoch, batch):
    model = Sequential()
    model.add(Dense(units=200, input_shape=(data_shape,), activation='relu'))
    #model.add(Dense(units=1440, activation='relu'))
    #model.add(Dense(units=360, activation='relu'))
    model.add(Dense(units=60, activation='relu'))
    #model.add(Dropout(0.25))
    model.add(Dense(units=6, activation='softmax'))
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    #Callback
    checkpoint_filepath = '/tmp/checkpoint.model.keras'
    my_callbacks = [
        keras.callbacks.EarlyStopping(monitor='loss', patience=my_patience, start_from_epoch=10),
        ModelCheckpoint(filepath=checkpoint_filepath, monitor='accuracy', mode='max', save_best_only=True)
        ]
    
    
    if(is_val_checked):
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val/100, random_state=42)
        history = model.fit(x=X_train, y=y_train, batch_size=int(batch), epochs=int(epoch), callbacks=my_callbacks, validation_data=(X_val, y_val))
    else:
        history = model.fit(x=X_train, y=y_train, batch_size=batch, epochs=epoch, callbacks=my_callbacks)
    
    keras.models.load_model(checkpoint_filepath)
    
    joblib.dump(model, './temp/temp_model1.pkl')
    return history