
# OddOneOut
### Unusual Financial Transaction Detection System

OddOneOut is a Python-based financial transaction analysis application that uses machine learning and Retrieval-Augmented Generation (RAG) to identify unusual transaction patterns and provide contextual risk explanations.

## Features

- CSV-based financial transaction upload
- Transaction validation and preprocessing
- Machine learning anomaly detection using Isolation Forest
- Relative anomaly risk scoring
- Rule-based transaction risk indicators
- Financial-risk knowledge retrieval using TF-IDF
- AI-generated explanations using Google Gemini
- Interactive Flask dashboard with transaction summaries

## Technology Stack

- Python
- Flask
- Pandas and NumPy
- Scikit-learn
- Isolation Forest
- TF-IDF and cosine similarity
- Google Gemini API
- HTML and CSS
- JavaScript

## How It Works

1. Upload a financial transaction CSV file.
2. The application validates and preprocesses transaction data.
3. Isolation Forest identifies unusual transaction patterns.
4. The application calculates relative anomaly scores.
5. Rule-based indicators identify potentially relevant risk factors.
6. The RAG retriever searches the financial-risk knowledge base.
7. Google Gemini generates contextual explanations using the retrieved information.
8. Results are displayed on the dashboard.

## Project Structure

```text
OddOneOut/
├── data/
├── knowledge_base/
├── models/
├── rag/
├── static/
│   ├── css/
│   └── js/
├── templates/
├── tests/
├── .env
├── .gitignore
├── app.py
├── requirements.txt
├── train_model.py
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd OddOneOut
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

### 6. Train the anomaly detection model

```bash
python train_model.py
```

### 7. Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Important Notes

- The project uses sample transaction data.
- Anomaly detection identifies unusual patterns, not confirmed fraud.
- Risk scores are relative to the uploaded transaction batch and are not calibrated fraud probabilities.
- AI-generated explanations are informational and should support human review rather than replace it.
- Never commit your `.env` file or expose your API key.

## Future Improvements

- Persistent transaction history
- Advanced interactive analytics
- Improved anomaly detection with real-world datasets
- Vector database-based semantic retrieval
- User authentication and role-based access

## Author

Janhavi Tambake
