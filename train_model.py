import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard

DATA_PATH = "dataset"

actions = np.array(['help', 'not_help'])

label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

for action in actions:
    path = os.path.join(DATA_PATH, action)

    for file_name in os.listdir(path):

        sequence = np.load(os.path.join(path, file_name))

        sequences.append(sequence)
        labels.append(label_map[action])

X = np.array(sequences)

y = to_categorical(labels).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2
)

model = Sequential()

model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,63)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))

model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(
    optimizer='Adam',
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

model.fit(X_train, y_train, epochs=50)

model.save('help_sign_model.h5')

print("Model training complete!")