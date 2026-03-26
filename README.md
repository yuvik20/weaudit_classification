# WeAudit Classification Service

A Flask-based microservice for automated transcription classification and anomaly detection in call center conversations. This service processes transcription data from a PostgreSQL database, performs real-time classification using machine learning models, and detects anomalies in conversation patterns.

## 🚀 Features

- **Real-time Transcription Processing**: Continuously monitors and processes transcription events from PostgreSQL database
- **Multi-language Support**: Handles both English and Hindi conversations
- **Anomaly Detection**: Uses Naive Bayes classifier to detect unusual conversation patterns
- **Text Summarization**: Provides text summarization capabilities using DistilBART model
- **Classification Pipeline**: Automatically classifies conversations into 9 different categories
- **RESTful API**: Provides endpoints for training, prediction, and summarization
- **Background Processing**: Runs classification tasks in background threads

## 📁 Project Structure

```
WeAudit-ClassificationService/
├── app.py                          # Main Flask application entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Git ignore rules
├── model/                          # Pre-trained ML models
│   ├── naive_bayes_model.pkl      # Anomaly detection model
│   └── tfidf_vectorizer.pkl       # Text vectorizer
├── uploads/                        # File upload directory
│   └── hindi_anomaly_dataset.csv  # Sample training dataset
└── apps/                          # Application modules
    ├── routes/                     # API route handlers
    │   ├── anomaly.py             # Anomaly detection endpoints
    │   ├── summarization.py       # Text summarization endpoints
    │   └── __init__.py
    ├── services/                   # Business logic services
    │   ├── classification_pipeline.py    # Main classification pipeline
    │   ├── classification_type.py        # Classification logic
    │   ├── anomaly_detector.py           # Anomaly detection service
    │   └── summary.py                    # Text summarization service
    └── db/                         # Database configuration
        └── db.py                   # Database connection settings
```

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8+
- PostgreSQL database
- Required Python packages (see requirements.txt)

### Environment Variables

Create a `.env` file in the root directory with the following variables:

```env
DB_NAME=postgres
DB_USER=postgres
DB_PASSWORD=root
DB_HOST=localhost
DB_PORT=5432
INTERVAL_SECONDS=60
```

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd WeAudit-ClassificationService
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up the database**
   - Ensure PostgreSQL is running
   - Create the required database and tables (see Database Schema section)

4. **Run the application**
   ```bash
   python app.py
   ```

The service will start on `http://localhost:5000` with background classification processing.

## 🗄️ Database Schema

The service expects the following PostgreSQL tables in the `winaudit` schema:

### Tables Required:
- `transcription_events` - Stores transcription events with classification status
- `transcription` - Contains transcription data with audio text
- `classification_flags` - Stores classification results
- `log_events` - Logs events and errors

## 🔌 API Endpoints

### Anomaly Detection

#### Train Anomaly Detector
```http
POST /anomaly/train
Content-Type: multipart/form-data

file: CSV file with 'text' and 'anomaly detection' columns
```

**Response:**
```json
{
  "message": "Model trained and saved successfully.",
  "classification_report": "...",
  "confusion_matrix": [[...], [...]]
}
```

#### Predict Anomaly
```http
POST /anomaly/predict
Content-Type: application/json

{
  "text": "Sample conversation text"
}
```

**Response:**
```json
{
  "input": "Sample conversation text",
  "prediction": "Anomaly" | "Not Anomaly"
}
```

### Text Summarization

#### Summarize Text
```http
POST /summary/sum_text
Content-Type: application/json

{
  "text": "Long text to be summarized"
}
```

**Response:**
```json
{
  "summary": "Summarized text content"
}
```

## 🔍 Classification Categories

The service classifies conversations into 9 categories:

1. **Greetings Present** - Detects greeting phrases in conversations
2. **Disclaimer Present** - Identifies call recording disclaimers
3. **Closing Present** - Detects conversation closing phrases
4. **Script Adherence** - Checks if agents follow scripts
5. **Permission Hold Transfer** - Identifies hold/transfer requests
6. **Agent Empathy** - Detects empathetic responses
7. **Agent Clarity** - Checks for clear communication
8. **Agent Professionalism** - Identifies professional behavior
9. **Personal Info Present** - Detects personal information sharing

## ⚙️ Configuration

### Classification Pipeline Settings

- **Processing Interval**: Set via `INTERVAL_SECONDS` environment variable (default: 60 seconds)
- **Database Connection**: Configured via environment variables
- **Model Directory**: Pre-trained models stored in `./model/` directory

### Background Processing

The service runs two background threads:
1. **Transcription Event Reader**: Monitors database for new transcription events
2. **Classification Flag Processor**: Processes queued transcriptions and updates database

## 📊 Monitoring & Logging

- **Log File**: `classification.log` with rotating file handler
- **Log Level**: INFO (configurable)
- **Error Handling**: Comprehensive error logging and database rollback mechanisms

## 🚀 Usage Examples

### Training the Anomaly Detector

```python
import requests

# Upload training data
with open('training_data.csv', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/anomaly/train', files=files)
    print(response.json())
```

### Making Predictions

```python
import requests

# Predict anomaly
data = {"text": "Hello, this is a test conversation"}
response = requests.post('http://localhost:5000/anomaly/predict', json=data)
print(response.json())
```

### Text Summarization

```python
import requests

# Summarize text
data = {"text": "Long conversation text to be summarized..."}
response = requests.post('http://localhost:5000/summary/sum_text', json=data)
print(response.json())
```

## 🔧 Dependencies

- **Flask**: Web framework
- **psycopg2-binary**: PostgreSQL database adapter
- **transformers**: Hugging Face transformers for NLP models
- **torch**: PyTorch for deep learning
- **scikit-learn**: Machine learning utilities
- **pandas**: Data manipulation
- **joblib**: Model serialization
- **spacy**: Natural language processing
- **bert-extractive-summarizer**: Text summarization

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is proprietary software. All rights reserved.

## 🆘 Support

For support and questions, please contact the development team or create an issue in the repository.