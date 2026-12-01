# Twitter Tweet Sentiment Analysis

A Streamlit application that classifies tweet text as **Negative**, **Neutral**, or **Positive** using a trained TensorFlow SimpleRNN model.

## Working URL:- "https://twitter-sentiment-analysis-using-deep-learning-9igtnuqxsgdjfdq.streamlit.app/"

## Features

- Text-to-sequence preprocessing with a saved Keras tokenizer
- Fixed-length sequence padding
- Three-class sentiment prediction
- Prediction confidence score
- Interactive Streamlit interface

## Project Structure

```text
.
|-- main.py                 # Streamlit application
|-- Project.ipynb           # Training and experimentation notebook
|-- model.h5                # Trained TensorFlow model
|-- tokenizer.plk           # Saved fitted tokenizer
|-- twitter_training.csv    # Training dataset
|-- twitter_validation.csv  # Validation dataset
`-- requirements.txt        # Python dependencies
```

## Requirements

- Python 3.10 or 3.11
- TensorFlow-compatible environment

## Installation

1. Clone the repository and enter the project directory.

```bash
git clone <your-repository-url>
cd <your-repository-directory>
```

2. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Application

From the project directory:

```bash
streamlit run main.py
```

Open the local URL shown by Streamlit, enter a tweet, and select **Predict Sentiment**.

## Retrain the Model

Open [Project.ipynb](Project.ipynb) in Jupyter Notebook or VS Code and run the cells from top to bottom. The notebook trains and saves `model.h5` and `tokenizer.plk`.

```bash
jupyter notebook Project.ipynb
```

## Model Input

The app converts text with `tokenizer.plk`, pads it to 99 tokens, and passes it to `model.h5`.

| Encoded class | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

## Dataset Format

The CSV files contain a four-column tweet record: ID, entity, sentiment label, and tweet text. The training notebook assigns column names explicitly so it does not depend on header rows.
