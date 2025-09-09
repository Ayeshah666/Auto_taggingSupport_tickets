# Customer Support Ticket Classifier

A machine learning model that classifies customer support tickets into different categories based on their descriptions. Built with Hugging Face Transformers and Gradio for an interactive interface.

## Features

- **Text Classification**: Uses DistilBERT-base-uncased for efficient text classification
- **Multi-class Prediction**: Returns top 3 predicted categories with confidence scores
- **Interactive Interface**: Gradio web interface for easy testing and demonstration
- **Training Pipeline**: Complete training and evaluation workflow

## Model Architecture

- **Base Model**: `distilbert-base-uncased`
- **Task**: Sequence classification
- **Training**: Fine-tuned on customer support ticket data
- **Output**: Probability distribution over ticket categories

## Installation

```bash
pip install numpy pandas torch transformers datasets gradio scikit-learn
```


### Training the Model

The notebook includes a complete training pipeline:

1. Loads and preprocesses customer support ticket data
2. Encodes labels using LabelEncoder
3. Tokenizes text using DistilBERT tokenizer
4. Fine-tunes the pre-trained model
5. Evaluates performance with classification report

### Running the Gradio Interface

```python
# Launch the interactive interface
demo.launch(share=True)
```

The interface allows you to:
- Enter ticket descriptions in the text box
- Click "Predict Ticket Type" to get classification results
- View top 3 predicted categories with confidence scores

## Dataset

The model uses a customer support ticket dataset with:
- **Input**: Ticket descriptions (text)
- **Output**: Ticket types (categorical labels)

## Performance

The model outputs a classification report showing precision, recall, and F1-score for each ticket category after training.


## Requirements

- Python 3.12.9+
- PyTorch
- Transformers
- Gradio
- Scikit-learn
- Pandas, NumPy

## License

This project is intended for educational and demonstration purposes.
