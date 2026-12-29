# SMS and Email Spam & Phishing Detection Using Machine Learning and DistilBERT

## Project Overview

This project presents an intelligent SMS Spam and Email Phishing Detection System using Classical Machine Learning algorithms and a fine-tuned DistilBERT Transformer model.

The system analyses text messages and emails to identify whether they are **Spam/Phishing** or **Legitimate (Ham)**.

It compares traditional machine learning models with DistilBERT and evaluates their performance across different datasets to understand how well they detect spam and phishing messages from unfamiliar sources.

A web-based application is developed using Streamlit, allowing users to enter messages and view predictions from both model types.

## Objectives

- Detect spam SMS messages and phishing emails automatically.
- Compare Classical Machine Learning models with DistilBERT.
- Evaluate model performance using different datasets.
- Study cross-dataset performance and distribution shifts.
- Improve detection through pooled multi-dataset training.
- Develop an interactive web application for real-time message classification.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application |
| Scikit-learn | Classical ML models |
| DistilBERT | Transformer-based classification |
| Hugging Face Transformers | NLP model implementation |
| TF-IDF | Text feature extraction |
| Pandas & NumPy | Data processing |
| PyTorch | Deep learning framework |
| Joblib | Model serialization |

## Machine Learning Algorithms

The project implements four classical machine learning algorithms:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (SVM)
4. Random Forest

Additionally, a fine-tuned **DistilBERT** model is used for contextual text classification.

## Datasets Used

The project uses five publicly available datasets.

### SMS Datasets
- UCI SMS Spam Collection
- Super Dataset (67,010 messages)

### Email Datasets
- SpamAssassin Public Corpus
- Enron Email Dataset
- Ling-Spam Dataset

SMS and email detection are treated as separate classification tasks.

## System Architecture

The system follows this workflow:

1. Input SMS or Email message.
2. Text preprocessing and cleaning.
3. Feature extraction using TF-IDF for classical models.
4. Classification using Classical ML models.
5. Classification using fine-tuned DistilBERT.
6. Display prediction labels and spam/phishing probabilities.
7. Compare predictions from both models.

## Experimental Evaluation

Three experiments are performed:

- **E1 – In-Dataset Testing:** Training and testing on the same dataset.
- **E2 – Cross-Dataset Testing:** Training on one dataset and testing on another dataset.
- **E3 – Pooled Training:** Training using combined datasets of the same task.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- False Positive Rate (FPR)
- ROC-AUC

## Results

Selected experimental results:

| Model | SMS F1-Score | Email F1-Score |
|---|---:|---:|
| Linear SVM | 0.9639 | 0.9806 |
| DistilBERT | 0.9524 | 0.9807 |

The results show that:

- Classical ML models perform well on in-dataset testing.
- Cross-dataset testing reveals a noticeable performance drop.
- DistilBERT shows better cross-dataset stability for SMS.
- Multinomial Naive Bayes shows the smallest average F1 drop for email.
- Pooled training improves generalization across different datasets.

## Web Application Features

The project includes an interactive Streamlit application.

**Main features:**

- SMS and Email classification.
- User-friendly message input.
- Spam and phishing prediction.
- Classical ML prediction.
- DistilBERT prediction.
- Spam/phishing probability scores.
- Side-by-side model comparison.
- Model agreement indicator.

## Project Structure

```text
sms-email-spam-detection/
│
├── app.py
├── predict.py
├── preprocess.py
├── requirements.txt
│
├── models/
│   ├── sms_classical.pkl
│   ├── email_classical.pkl
│   ├── sms_distilbert/
│   └── email_distilbert/
│
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tanmay-mohite/sms-email-spam-detection.git
```

### 2. Navigate to the project directory

```bash
cd sms-email-spam-detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

**Note:** The trained model files must be available in their expected directories before running the application.

## Limitations

- Only English-language messages are supported.
- Spam and phishing are combined into one positive classification category.
- DistilBERT processes a maximum of 256 tokens.
- Model performance can vary across different datasets.
- More datasets and multi-class classification can improve future versions.

## Future Enhancements

- Multi-class classification (Ham, Spam, and Phishing).
- Support for additional languages.
- More diverse training datasets.
- Improved detection of newly emerging phishing techniques.
- Explainable AI to highlight suspicious words and phrases.
- Improved model performance on unseen datasets.

## Authors

**Tanmay Mohite**  
**Mugdha Karekar**

Department of Computer Science  
Ismail Yusuf College of Arts, Commerce and Science  
University of Mumbai

B.Sc. Computer Science – Semester VI  
Mini Project – II (MJP8)  
Academic Year: 2026–27

## Acknowledgement

We sincerely thank our project guide and the Department of Computer Science for their valuable guidance and support throughout this project.

## License

This project is developed for academic and educational purposes.