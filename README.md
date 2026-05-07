# Drug Reviews NLP Sentiment Analysis

## Setup

Clone the repository:

```bash
git clone <your-repository-url>
cd <project-folder>
```

Install all required dependencies:

```bash
pip install -r requirements.txt
```

---

## Required Files

Before running the application, make sure the following files are available.

### Processed Dataset

Run the preprocessing notebook first to generate:

```bash
merged.csv
```

This file contains the cleaned and processed dataset used throughout the application.

### Trained Models

The following trained model files are also required:

```bash
random_forest_model.pkl
w2v.model
```

Without these files, the Streamlit application will not function correctly.

---

## Running the Streamlit Application

Launch the dashboard using:

```bash
streamlit run ui.py
```

The application will open locally in your browser.

---

# Project Overview

This project applies Natural Language Processing (NLP) and Machine Learning techniques to analyze patient drug reviews and classify their sentiment into:
- Positive
- Neutral
- Negative

The system processes large-scale healthcare text data, extracts linguistic patterns, and evaluates multiple machine learning and deep learning models for sentiment classification.

---

# NLP Pipeline

The preprocessing pipeline includes:
- Text cleaning
- Tokenization
- Custom stopword filtering
- Lemmatization
- POS-based phrase extraction
- Named Entity Recognition (NER)

Additional NLP techniques:
- LDA Topic Modeling
- Word2Vec Embeddings
- SMOTE balancing

---

# Models Used

The following models were trained and evaluated:
- Logistic Regression
- Gradient Boosting Classifier
- Random Forest Classifier
- Artificial Neural Network (ANN)

---

# Results

| Model | Accuracy |
|---|---|
| Logistic Regression | 63.7% |
| Gradient Boosting | 62.4% |
| ANN | 70.1% |
| Random Forest | 84.0% |
| Tuned Random Forest | 88.5% |

---

# Key Findings

- Random Forest achieved the best overall performance
- SMOTE improved learning on minority sentiment classes
- Medical reviews contain highly nuanced and context-dependent language
- Traditional NLP libraries struggle with specialized biomedical terminology
- Deep learning models improved contextual understanding but still faced challenges with complex reviews

---

# Future Improvements

Potential future work includes:
- BERT / BioBERT integration
- SciSpacy / MedSpaCy support
- Larger biomedical datasets
- Transformer-based architectures
- Improved handling of rare medical conditions

---

# Technologies Used

- Python
- Streamlit
- Scikit-learn
- TensorFlow / Keras
- NLTK
- SpaCy
- Gensim
- Plotly
- Matplotlib
- Seaborn