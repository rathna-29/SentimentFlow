# SentimentFlow – Multi-Container Real-Time Sentiment Dashboard

## Project Overview

SentimentFlow is an AI-powered sentiment analysis application that analyses customer reviews and classifies them into three sentiment categories: Positive, Neutral, and Negative.

It uses a pretrained Hugging Face Transformer model to perform sentiment prediction, FastAPI to provide backend services, Streamlit to deliver an interactive dashboard, and Redis to store review history.

The application is containerized using Docker and orchestrated through Docker Compose, enabling the frontend, backend, and database to run as interconnected services.

## Key Features

- AI-powered sentiment classification.
- Three sentiment categories: Positive, Neutral, and Negative.
- Confidence scores and sentiment probability visualization.
- Interactive dark-themed dashboard.
- Real-time review analysis.
- Review history storage using Redis.
- Sentiment distribution analytics.
- Input validation and error handling.
- Backend and database health monitoring.
- Interactive API documentation using Swagger UI.
- Multi-container deployment using Docker Compose.
- Persistent data storage using Docker named volumes.
- Automatic retention of the latest 100 analysed reviews.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI |
| Machine Learning | Hugging Face Transformers |
| Pretrained Model | DistilBERT multilingual sentiment model |
| Database | Redis |
| Data Processing | Pandas |
| Programming Language | Python 3.12 |
| Containerization | Docker |
| Orchestration | Docker Compose |

## System Architecture

```text
                       USER
                         |
                         v
               STREAMLIT FRONTEND
                   Port 8501
                         |
                         v
                  FASTAPI BACKEND
                   Port 8000
                         |
                +--------+--------+
                |                 |
                v                 v
         TRANSFORMER MODEL       REDIS
          (Hugging Face)        DATABASE
                                Port 6379
                                  |
                                  v
                          REVIEW HISTORY
                +-----------------+
                |
                v
         SENTIMENT RESULTS
                |
                v
       DASHBOARD ANALYTICS
```

## Application Screenshots

Screenshots of the SentimentFlow dashboard will be added here to demonstrate the application interface, sentiment predictions, analytics, and review history.

## Project Structure

```text
SentimentFlow/
│
├── backend/
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── Dockerfile
│   ├── app.py
│   └── requirements.txt
│
├── docker-compose.yml
└── README.md
```

## How to Run the Project

### Prerequisites

- Python 3.12
- Docker Desktop
- Docker Compose

### Step 1: Clone the Repository

```bash
git clone https://github.com/rathna-29/SentimentFlow.git
cd SentimentFlow
```

### Step 2: Build and Start the Containers

```bash
docker compose up -d --build
```

This command builds the application images and starts the frontend, backend, and Redis containers.

### Step 3: Check Container Status

```bash
docker compose ps
```

This command displays the status of the running containers and their health.

### Step 4: Access the Application

Once all services are running, access the application using the following URLs:

- **Frontend Dashboard:** http://localhost:8501
- **Backend API:** http://localhost:8000
- **Swagger API Documentation:** http://localhost:8000/docs
- **Backend Health Check:** http://localhost:8000/health

### Step 5: Stop the Application

```bash
docker compose down
```

This stops and removes the containers and default Compose network. Named volumes are retained unless explicitly removed.

## API Endpoints

| HTTP Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns the API welcome message |
| GET | `/health` | Checks backend and Redis health status |
| POST | `/predict` | Analyses text and predicts sentiment |
| GET | `/history` | Retrieves previously analysed reviews |

## Machine Learning Model

SentimentFlow uses the pretrained Hugging Face model:

**Model:** `lxyuan/distilbert-base-multilingual-cased-sentiments-student`

The model processes the input review and generates probability scores for Positive, Neutral, and Negative sentiment classes.

The sentiment category with the highest predicted probability is returned as the final classification, along with its confidence score and the probability scores of all three categories.

## Data Persistence

Redis is used to store analysed reviews, including their text, predicted sentiment, confidence scores, probability scores, unique IDs, and timestamps.

A Docker named volume provides persistent storage for Redis data across container restarts.

The application retains the latest 100 analysed reviews to support review history and sentiment analytics.

## Future Enhancements

- Fine-tuning the sentiment analysis model using domain-specific datasets.
- Improving neutral sentiment classification.
- Advanced sentiment trend visualizations.
- User authentication and role-based access control.
- Cloud deployment and scalability improvements.

## Author

**R. Rathna Mala**

Artificial Intelligence and Machine Learning

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
