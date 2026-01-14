import numpy as np

from tensorflow.keras.datasets import imdb

max_features = 10000

imdb.load_data(num_words=max_features)

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_features)

print(f"Training data shape: {len(X_train)}, Training labels shape: {len(y_train)}")
print(f"Testing data shape: {len(X_test)}, Testing labels shape: {len(y_test)}")

X = np.concatenate((X_train, X_test), axis=0)
y = np.concatenate((y_train, y_test), axis=0)

split_index = int(0.8 * len(X))

X_train = X[:split_index]
y_train = y[:split_index]

X_test = X[split_index:]
y_test = y[split_index:]

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print(X_train[0])
print(y_train[0])

from tensorflow.keras.preprocessing import sequence
max_len=200
X_train = sequence.pad_sequences(X_train, maxlen=max_len)
X_test = sequence.pad_sequences(X_test, maxlen=max_len)
print(X_train.shape)

# Apply LSTM architecture
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense,Dropout

model=Sequential()

model.add(Embedding(
            input_dim=max_features, 
            output_dim=128, 
            input_length=max_len
        ))

model.add(LSTM(128, return_sequences=False))
model.add(Dropout(0.5))

model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer='adam',
    loss='binary_crossentropy', 
    metrics=['accuracy']
)
model.summary()


# LSTM model Training
from tensorflow.keras.callbacks import EarlyStopping
early_stopping = EarlyStopping(
                   monitor='val_loss', 
                   patience=5, 
                   restore_best_weights=True)

history = model.fit(
                X_train, y_train, 
                epochs=20, 
                batch_size=32, 
                validation_split=0.2, 
                callbacks=[early_stopping])


# Evaluation & Prediction
import matplotlib.pyplot as plt
accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(1, len(accuracy) + 1)
plt.figure(figsize=(7, 4))

plt.plot(epochs, accuracy, color='blue', marker='o', label='Training accuracy')
plt.plot(epochs, val_accuracy, color='green', marker='s', label='Validation accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 4))
plt.plot(epochs, loss, color='red', marker='o', label='Training loss')
plt.plot(epochs, val_loss, color='orange', marker='s', label='Validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

model.save('LSTM_imdb_model.h5')
from tensorflow.keras.models import load_model
model = load_model('LSTM_imdb_model.h5')
model.summary()

test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f'Test Loss: {test_loss}')
print(f'Test Accuracy: {test_accuracy}')

sample_review = X_test[1]
sample_review
len(sample_review)
len(sample_review.reshape(1, -1))

prediction = model.predict(sample_review.reshape(1, -1))

prediction

sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
print("Predicted Sentiment:", sentiment)
print("Prediction Score:", prediction[0][0])

print("Actual label:", "Positive" if y_test[0] == 1 else "Negative")

##The model converts movie reviews into word embeddings, 
# processes them as integers, pads them to a uniform length, 
# and trains a LSTM to classify the sentiment of the reviews. 
# The model's performance is evaluated on a test set, 
# and predictions can be made on individual reviews.
