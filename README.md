# IMDB Sentiment Analysis with LSTM

A deep learning project that uses a Long Short-Term Memory (LSTM) network to classify movie reviews from the IMDB dataset as positive or negative.

## Project Overview

This project implements a sentiment analysis model using TensorFlow/Keras to predict whether movie reviews are positive or negative. The model uses an LSTM architecture with word embeddings and dropout layers to process sequential text data.

## Dataset

- **Source**: IMDB Movie Reviews Dataset (via Keras)
- **Size**: 50,000 movie reviews
- **Classes**: Binary (Positive/Negative)
- **Vocabulary**: Top 10,000 most frequent words
- **Split**: 80% training, 20% testing

## Model Architecture

```
Model: Sequential
_________________________________________________________________
Layer (type)                 Output Shape              Params
=================================================================
Embedding                    (None, 200, 128)          1,280,000
LSTM                         (None, 128)               131,584
Dropout                      (None, 128)               0
Dense                        (None, 1)                 129
=================================================================
```

### Key Components:
- **Embedding Layer**: Converts word indices to 128-dimensional vectors (10,000 vocabulary size)
- **LSTM Layer**: 128 units for sequence processing with memory cells
- **Dropout Layer**: 0.5 dropout rate to prevent overfitting
- **Dense Layer**: Single output neuron with sigmoid activation for binary classification

## Features

- Word embedding representation
- LSTM architecture for better long-term dependency handling
- Dropout regularization to prevent overfitting
- Sequence padding to uniform length (200 words)
- Early stopping to prevent overfitting
- Training/validation accuracy and loss visualization
- Model persistence (saved as `.h5` file)
- Individual review prediction capability
- Interactive Streamlit web interface

## Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

### Dependencies:
- tensorflow==2.15.0
- numpy
- matplotlib
- keras
- pandas
- scikit-learn
- tensorboard
- streamlit

## Installation & Setup

1. Clone or download this repository
2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
   Or run the training script directly:
   ```bash
   python lstm.py
   ```

## Usage

### Option 1: Streamlit Web App (Recommended)

Run the interactive web application:

```bash
streamlit run app.py
```

The Streamlit app provides:
- **Home Page**: Project overview and information
- **Train Model**: Interactive model training with customizable hyperparameters
- **Predict Sentiment**: Real-time sentiment analysis for custom movie reviews

Features:
- Visual training progress and metrics
- Interactive prediction interface
- Sample reviews to test
- Real-time confidence scores

### Option 2: Command Line Training

```bash
python lstm.py
```

The script will:
1. Load and preprocess the IMDB dataset
2. Train the LSTM model with early stopping
3. Generate accuracy and loss plots
4. Save the trained model as `LSTM_imdb_model.h5`
5. Evaluate on test data
6. Make sample predictions

### Making Predictions

The model predicts sentiment scores between 0 and 1:
- **Score > 0.5**: Positive sentiment
- **Score ≤ 0.5**: Negative sentiment

## Results

The model is trained with:
- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy
- **Epochs**: Up to 20 (with early stopping)
- **Batch Size**: 32
- **Validation Split**: 20%

Performance metrics are displayed after training, including test loss and test accuracy.

## Visualizations

The project generates two plots:
1. **Training vs Validation Accuracy** (`Figure_1(Accuracy).png`)
2. **Training vs Validation Loss** (`Figure_2(Loss).png`)

These visualizations help monitor model performance and detect overfitting.

## Project Structure

```
LSTM/
│
├── app.py                    # Streamlit web application
├── lstm.py                   # Main training script
├── requirements.txt          # Project dependencies
├── LSTM_imdb_model.h5        # Saved trained model
└── README.md                 # Project documentation
```

## Model Workflow

1. **Data Loading**: Load IMDB dataset with 10,000 most frequent words
2. **Data Preprocessing**: Concatenate and resplit data (80-20)
3. **Sequence Padding**: Pad sequences to length 200
4. **Model Building**: Create Sequential model with Embedding, LSTM, Dropout, and Dense layers
5. **Training**: Train with early stopping callback
6. **Evaluation**: Assess performance on test set
7. **Prediction**: Classify individual reviews

## Key Hyperparameters

- `max_features`: 10,000 (vocabulary size)
- `max_len`: 200 (sequence length)
- `embedding_dim`: 128
- `lstm_units`: 128
- `dropout_rate`: 0.5
- `epochs`: 20 (max)
- `batch_size`: 32
- `early_stopping_patience`: 5

## Future Improvements

- Implement bidirectional LSTM for better context understanding
- Experiment with GRU layers as an alternative
- Try stacked LSTM layers for deeper architecture
- Add more dropout layers or adjust dropout rates
- Experiment with different embedding dimensions
- Try pre-trained word embeddings (GloVe, Word2Vec)
- Experiment with different optimizers and learning rates
- Add attention mechanisms

## License

This project is for educational purposes.

## Author

Krishnendu Raut

## Acknowledgments

- IMDB Dataset provided by Keras
- TensorFlow/Keras framework
