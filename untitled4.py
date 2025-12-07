import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from kerastuner.tuners import RandomSearch
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

# Örnek bir veri setini yükle
data = load_iris()
X, y = data.data, data.target

# Veriyi eğitim ve test setlerine ayır
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Verilerinizi yükleyin veya oluşturun
# X_train, y_train şeklinde eğitim verilerinizi ve etiketlerinizi içermelidir.

def build_model(hp):
    model = keras.Sequential()
    model.add(layers.Input(shape=(X_train.shape[1],)))

    # Hyperparameter'ları alarak modeli oluşturun
    for i in range(hp.Int('num_layers', min_value=1, max_value=5, step=1)):
        model.add(layers.Dense(units=hp.Int('units_' + str(i), min_value=8, max_value=128, step=8),
                               activation=hp.Choice('activation_' + str(i), values=['relu', 'sigmoid']),
                               kernel_initializer='he_normal'))

    model.add(layers.Dense(1, activation='sigmoid'))

    # Modeli derleyin
    model.compile(optimizer=keras.optimizers.Adam(hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    return model

# KerasTuner RandomSearch tuner'ı oluşturun
tuner = RandomSearch(
    build_model,
    objective='val_accuracy',
    max_trials=5,  # Denenecek farklı hyperparameter kombinasyonları sayısı
    executions_per_trial=2,  # Her bir modelin kaç kez eğitileceği
    directory='my_tuning_dir',  # Kaydedilecek dizin
    project_name='my_tuning_project'  # Kaydedilecek proje adı
)

# Tuner'ı kullanarak hyperparameter tuning işlemini gerçekleştirin
tuner.search(X_train, y_train, epochs=10, validation_data=(X_val, y_val))

# En iyi modeli ve hyperparameter'ları alın
best_model = tuner.get_best_models(num_models=1)[0]
best_hyperparameters = tuner.get_best_hyperparameters(num_trials=1)[0]

# En iyi modeli ve hyperparameter'ları yazdırın
print("En iyi model:")
best_model.summary()
print("\nEn iyi hyperparameter'lar:")
print(best_hyperparameters.values)
