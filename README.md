# Sentiment-Analysis-using-GRU
This project demonstrates **Sentiment Analysis** using a **Gated Recurrent Unit (GRU)**-based Recurrent Neural Network in **TensorFlow/Keras**. It is implemented in a Google Colab notebook, complete with output cells to show training and evaluation results.
## 🔍 Overview

Sentiment analysis is the task of classifying text (e.g., movie reviews, tweets) based on the emotional tone (positive, negative, or neutral). In this notebook:

- We preprocess text data
- Tokenize and pad sequences
- Build a GRU-based RNN
- Train and evaluate the model
- Display predictions on test samples

---

## 📌 Features

- GRU-based model for sequence learning
- Preprocessing with Keras tokenizer
- Embedding layer for word representations
- Training accuracy and loss tracking
- Evaluation on test data
- Text predictions with sentiment labels
- GPU-accelerated via Google Colab

---
## 🧰 Requirements

If you're running locally:

```bash
pip install -r requirements.txt
Dependencies:

Python 3.7+

TensorFlow 2.x

NumPy

scikit-learn

Matplotlib

🧠 Dataset

You can use any labeled sentiment dataset. For example:

IMDB Movie Reviews

Twitter Sentiment Dataset

Custom CSV with 'text' and 'label' columns

The dataset is split into training and testing sets, with preprocessing including:

Lowercasing

Removing punctuation/special characters

Tokenization

Padding sequences to equal length

🏗️ Model Architecture
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length),
    tf.keras.layers.GRU(64),
    tf.keras.layers.Dense(1, activation='sigmoid')
])


Embedding layer: turns tokens into dense vectors

GRU layer: learns temporal features

Dense layer: binary classification (positive/negative)

📊 Training & Evaluation

Loss: Binary Crossentropy

Optimizer: Adam

Metrics: Accuracy

Example output:

Epoch 5/10
...
Accuracy: 91.2%
Loss: 0.22

🔍 Sample Predictions
sample_texts = ["I love this movie!", "It was terrible and boring."]
model.predict(sample_texts)


Output:

"I love this movie!" → Positive  
"It was terrible and boring." → Negative

📈 Visualizations

Accuracy and loss curves

Confusion matrix

Classification report

Example:

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

💾 Save and Load Model
model.save("sentiment_gru_model.h5")
# Load later:
model = tf.keras.models.load_model("sentiment_gru_model.h5")




