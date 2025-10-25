import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.utils import to_categorical

# Load dataset
df = pd.read_csv('tweet.csv')

# Text cleaning function
def clean_text(text):
    text = re.sub(r'http\S+', '', text)    # remove URLs
    text = re.sub(r'#\S+', '', text)       # remove hashtags
    text = re.sub(r'@\S+', '', text)       # remove mentions
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # keep only letters and spaces
    text = text.lower()                     # convert to lowercase
    return text

# Apply text cleaning
df['clean_text'] = df['text'].apply(clean_text)

# Convert text to numeric features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['clean_text']).toarray()

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['airline_sentiment'])
y = to_categorical(y)

# Split dataset into training and testing
X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
    X, y, df['clean_text'], test_size=0.2, random_state=42
)

# Build the neural network model
model = Sequential()
model.add(Dense(128, input_dim=X.shape[1], activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(y.shape[1], activation='softmax'))

# Compile the model
optimizer = SGD(learning_rate=0.01, momentum=0.9)
model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print("Test accuracy:", round(accuracy * 100, 2), "%")

# Make predictions
predictions = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)
actual_labels = np.argmax(y_test, axis=1)

predicted_sentiments = label_encoder.inverse_transform(predicted_classes)
actual_sentiments = label_encoder.inverse_transform(actual_labels)

for i in range(10):
    print(f"\nTweet : {text_test.iloc[i]}")
    print(f"Actual Sentiment : {actual_sentiments[i]}")
    print(f"Predicted Sentiment : {predicted_sentiments[i]}")

results_df = pd.DataFrame({
    'Tweet': text_test,
    'Actual_Sentiment': actual_sentiments,
    'Predicted_Sentiment': predicted_sentiments
})
results_df.to_csv('tweet_predictions.csv', index=False)
print("\nCSV file saved as 'tweet_predictions.csv'")