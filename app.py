import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os

# Page config
st.set_page_config(page_title="IMDB Sentiment Analysis", page_icon="🎬", layout="wide")

# Title
st.title("🎬 IMDB Sentiment Analysis with LSTM")
st.markdown("Analyze movie review sentiments using a Long Short-Term Memory (LSTM) Network")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Select Page", ["Home", "Train Model", "Predict Sentiment"])

# Constants
MAX_FEATURES = 10000
MAX_LEN = 200
MODEL_PATH = 'LSTM_imdb_model.h5'

# Load word index for decoding
@st.cache_resource
def get_word_index():
    return imdb.get_word_index()

# HOME PAGE
if page == "Home":
    st.header("📊 Project Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Information")
        st.write("- **Source**: IMDB Movie Reviews")
        st.write("- **Size**: 50,000 reviews")
        st.write("- **Classes**: Positive/Negative")
        st.write("- **Vocabulary**: 10,000 words")
        st.write("- **Split**: 80% train, 20% test")
    
    with col2:
        st.subheader("Model Architecture")
        st.write("- **Embedding Layer**: 128 dimensions")
        st.write("- **SimpleRNN Layer**: 128 units")
        st.write("- **Dense Layer**: 1 output (sigmoid)")
        st.write("- **Total Parameters**: ~1.3M")
    
    st.subheader("🚀 How to Use")
    st.write("1. **Train Model**: Train a new RNN model on IMDB dataset")
    st.write("2. **Predict Sentiment**: Use trained model to analyze movie reviews")
    
    if os.path.exists(MODEL_PATH):
        st.success("✅ Trained model found! You can go to 'Predict Sentiment' page.")
    else:
        st.warning("⚠️ No trained model found. Please train the model first.")

# TRAIN MODEL PAGE
elif page == "Train Model":
    st.header("🔧 Train RNN Model")
    
    col1, col2 = st.columns(2)
    with col1:
        epochs = st.slider("Epochs", 5, 50, 20)
        batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
    with col2:
        patience = st.slider("Early Stopping Patience", 3, 10, 5)
        validation_split = st.slider("Validation Split", 0.1, 0.3, 0.2)
    
    if st.button("🚀 Start Training", type="primary"):
        with st.spinner("Loading IMDB dataset..."):
            (X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=MAX_FEATURES)
            
            X = np.concatenate((X_train, X_test), axis=0)
            y = np.concatenate((y_train, y_test), axis=0)
            
            split_index = int(0.8 * len(X))
            X_train = X[:split_index]
            y_train = y[:split_index]
            X_test = X[split_index:]
            y_test = y[split_index:]
            
            X_train = sequence.pad_sequences(X_train, maxlen=MAX_LEN)
            X_test = sequence.pad_sequences(X_test, maxlen=MAX_LEN)
            
            st.success(f"✅ Data loaded: {len(X_train)} training, {len(X_test)} testing samples")
        
        with st.spinner("Building model..."):
            model = Sequential([
                Embedding(input_dim=MAX_FEATURES, output_dim=128,input_length=MAX_LEN),
                LSTM(128),
                Dropout(0.5),
                Dense(1, activation='sigmoid')
            ])
            model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            st.success("✅ Model built successfully")
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        with st.spinner("Training model..."):
            early_stopping = EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)
            history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, 
                              validation_split=validation_split, callbacks=[early_stopping], verbose=0)
            
            progress_bar.progress(100)
            status_text.success("✅ Training completed!")
        
        # Save model
        model.save(MODEL_PATH)
        st.success(f"✅ Model saved as {MODEL_PATH}")
        
        # Evaluate
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Test Loss", f"{test_loss:.4f}")
        with col2:
            st.metric("Test Accuracy", f"{test_accuracy:.4f}")
        
        # Plot training history
        st.subheader("📈 Training History")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs_range = range(1, len(history.history['accuracy']) + 1)
        
        ax1.plot(epochs_range, history.history['accuracy'], 'bo-', label='Training')
        ax1.plot(epochs_range, history.history['val_accuracy'], 'go-', label='Validation')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Training vs Validation Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        ax2.plot(epochs_range, history.history['loss'], 'ro-', label='Training')
        ax2.plot(epochs_range, history.history['val_loss'], 'o-', color='orange', label='Validation')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Loss')
        ax2.set_title('Training vs Validation Loss')
        ax2.legend()
        ax2.grid(True)
        
        st.pyplot(fig)

# PREDICT SENTIMENT PAGE
elif page == "Predict Sentiment":
    st.header("🔮 Predict Movie Review Sentiment")
    
    if not os.path.exists(MODEL_PATH):
        st.error("❌ No trained model found! Please train the model first.")
    else:
        model = load_model(MODEL_PATH)
        st.success("✅ Model loaded successfully")
        
        # Text input
        review_text = st.text_area("Enter your movie review:", height=150, 
                                   placeholder="Type your movie review here...")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            predict_button = st.button("🎯 Predict Sentiment", type="primary")
        
        if predict_button and review_text:
            with st.spinner("Analyzing sentiment..."):
                # Get word index
                word_index = get_word_index()
                
                # Preprocess text
                words = review_text.lower().split()
                encoded_review = [word_index.get(word, 2) + 3 for word in words]
                encoded_review = [min(w, MAX_FEATURES-1) for w in encoded_review]
                
                # Pad sequence
                padded_review = sequence.pad_sequences([encoded_review], maxlen=MAX_LEN)
                
                # Predict
                prediction = model.predict(padded_review, verbose=0)[0][0]
                
                # Display results
                st.subheader("📊 Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    sentiment = "Positive 😊" if prediction > 0.5 else "Negative 😞"
                    st.metric("Sentiment", sentiment)
                
                with col2:
                    st.metric("Confidence Score", f"{prediction:.4f}")
                
                with col3:
                    confidence_pct = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
                    st.metric("Confidence %", f"{confidence_pct:.2f}%")
                
                # Progress bar for visualization
                st.subheader("Sentiment Score")
                st.progress(float(prediction))
                
                if prediction > 0.7:
                    st.success("🎉 Strongly Positive Review!")
                elif prediction > 0.5:
                    st.info("👍 Positive Review")
                elif prediction > 0.3:
                    st.warning("👎 Negative Review")
                else:
                    st.error("😞 Strongly Negative Review")
        
        elif predict_button:
            st.warning("⚠️ Please enter a review text first!")
        
        # Sample reviews
        st.subheader("💡 Try Sample Reviews")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Positive Sample"):
                st.session_state.sample = "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout. Highly recommended!"
        
        with col2:
            if st.button("Negative Sample"):
                st.session_state.sample = "Terrible movie. Waste of time and money. The plot was boring and the acting was awful. Would not recommend."
        
        if 'sample' in st.session_state:
            st.text_area("Sample Review:", value=st.session_state.sample, height=100, key="sample_display")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("IMDB Sentiment Analysis using LSTM\n\nBuilt with TensorFlow & Streamlit")
st.sidebar.markdown("**Author**: Krishnendu Raut💕❤️")
