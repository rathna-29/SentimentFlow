
import streamlit as st
import pandas as pd
import requests


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="SentimentFlow",
    page_icon="📊",
    layout="wide"
)


# -----------------------------------
# CUSTOM DASHBOARD STYLING
# -----------------------------------

st.markdown(
    """
    <style>

    /* Main application background */
    .stApp {
        background-color: #0E1117;
        color: #F0F2F6;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Main headings */
    h1, h2, h3 {
        color: #F0F2F6 !important;
        font-weight: 700 !important;
    }

    /* Description text */
    p {
        color: #B8C1CC;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1A2230;
        border: 1px solid #29384B;
        padding: 20px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #AAB8C8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #55B8FF !important;
        font-weight: 700;
    }

    /* Buttons */
    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #1976D2;
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 20px;
        font-weight: 600;
        transition: 0.2s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #258BE8;
        color: white;
        border: none;
    }

    /* Review input */
    .stTextArea textarea {
        background-color: #1A2230;
        color: #F0F2F6;
        border: 1px solid #34445A;
        border-radius: 10px;
    }

    /* Dataframe styling */
    [data-testid="stDataFrame"] {
        border: 1px solid #29384B;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Divider */
    hr {
        border-color: #29384B;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# -----------------------------------
# BACKEND CONFIGURATION
# -----------------------------------

API_URL = "http://backend:8000"


# -----------------------------------
# PAGE TITLE
# -----------------------------------

st.title("📊 SentimentFlow")

st.subheader(
    "Multi-Container Real-Time Sentiment Dashboard"
)

st.write(
    "Analyse customer reviews using AI and "
    "monitor sentiment trends in real time."
)

st.divider()


# -----------------------------------
# BACKEND CONNECTION
# -----------------------------------

def get_history():

    try:
        response = requests.get(
            f"{API_URL}/history",
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            raise ValueError("Invalid history response format")

        history = data.get("history", [])

        if not isinstance(history, list):
            raise ValueError("History must be a list")

        return history

    except requests.exceptions.Timeout:
        st.error(
            "Backend request timed out. Please try again."
        )

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to the backend. "
            "Please check whether the API is running."
        )

    except requests.exceptions.HTTPError as error:
        st.error(
            f"Backend returned an HTTP error: {error}"
        )

    except ValueError as error:
        st.error(
            f"Invalid backend response: {error}"
        )

    except requests.exceptions.RequestException as error:
        st.error(
            f"Unable to retrieve review history: {error}"
        )

    return None


# -----------------------------------
# REVIEW INPUT
# -----------------------------------

st.header("📝 Analyse a Review")

with st.form("sentiment_form"):

    review_text = st.text_area(
        "Enter your customer review:",
        placeholder="Example: This product is amazing and very useful!",
        height=120,
        max_chars=2000
    )

    analyse_button = st.form_submit_button(
        "🔍 Analyse Sentiment",
        use_container_width=True
    )


# -----------------------------------
# SENTIMENT PREDICTION
# -----------------------------------

if analyse_button:

    if not review_text.strip():

        st.warning(
            "Please enter a review before analysing."
        )

    else:

        try:

            with st.spinner(
                "Analysing sentiment using AI..."
            ):

                response = requests.post(
                    f"{API_URL}/predict",
                    json={"text": review_text.strip()},
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                required_fields = [
                    "id",
                    "text",
                    "sentiment",
                    "confidence",
                    "scores",
                    "timestamp"
                ]

                if not isinstance(result, dict):
                    raise ValueError(
                        "Invalid prediction response format"
                    )

                if not all(
                    field in result
                    for field in required_fields
                ):
                    raise ValueError(
                        "Prediction response is missing required fields"
                    )

                if not isinstance(result["scores"], dict):
                    raise ValueError(
                        "Invalid sentiment scores"
                    )

                if not isinstance(
                    result["confidence"],
                    (int, float)
                ):
                    raise ValueError(
                        "Invalid confidence value"
                    )

                st.session_state["latest_result"] = result

            st.success(
                "Sentiment analysis completed successfully!"
            )

        except requests.exceptions.Timeout:
            st.error(
                "Prediction request timed out. "
                "The AI model may be taking longer than expected."
            )

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to the backend. "
                "Please check whether the API is running."
            )

        except requests.exceptions.HTTPError as error:
            st.error(
                f"Backend prediction error: {error}"
            )

        except ValueError as error:
            st.error(
                f"Invalid prediction response: {error}"
            )

        except requests.exceptions.RequestException as error:
            st.error(
                f"Prediction request failed: {error}"
            )


# -----------------------------------
# DISPLAY LATEST PREDICTION
# -----------------------------------

if "latest_result" in st.session_state:

    result = st.session_state["latest_result"]

    st.subheader("🎯 Prediction Result")

    col1, col2, col3 = st.columns(3)

    sentiment = result["sentiment"]
    confidence = result["confidence"]

    col1.metric(
        "Predicted Sentiment",
        sentiment
    )

    col2.metric(
        "Confidence",
        f"{confidence * 100:.2f}%"
    )

    col3.metric(
        "Review ID",
        result["id"][:8]
    )

    st.write("**Sentiment Probability Scores**")

    score_data = pd.DataFrame(
        {
            "Sentiment": list(
                result["scores"].keys()
            ),
            "Probability": [
                value * 100
                for value in result["scores"].values()
            ]
        }
    )

    st.bar_chart(
        score_data,
        x="Sentiment",
        y="Probability"
    )

    st.divider()


# -----------------------------------
# REVIEW HISTORY
# -----------------------------------

st.header("📈 Sentiment Analytics")

history = get_history()

if history is not None:

    if history:

        df = pd.DataFrame(history)

        required_columns = [
            "text",
            "sentiment",
            "confidence",
            "timestamp"
        ]

        if all(
            column in df.columns
            for column in required_columns
        ):

            total_reviews = len(df)

            sentiment_counts = (
                df["sentiment"]
                .value_counts()
                .reindex(
                    [
                        "POSITIVE",
                        "NEUTRAL",
                        "NEGATIVE"
                    ],
                    fill_value=0
                )
            )

            positive_count = int(
                sentiment_counts["POSITIVE"]
            )

            neutral_count = int(
                sentiment_counts["NEUTRAL"]
            )

            negative_count = int(
                sentiment_counts["NEGATIVE"]
            )

            # Dashboard metrics

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Reviews",
                total_reviews
            )

            col2.metric(
                "😊 Positive",
                positive_count
            )

            col3.metric(
                "😐 Neutral",
                neutral_count
            )

            col4.metric(
                "😠 Negative",
                negative_count
            )

            st.divider()

            # Sentiment distribution chart

            st.subheader(
                "📊 Sentiment Distribution"
            )

            chart_data = pd.DataFrame(
                {
                    "Number of Reviews": sentiment_counts
                }
            )

            st.bar_chart(chart_data)

            st.divider()

            # Recent review history

            st.subheader(
                "🕒 Recent Review History"
            )

            display_df = df[
                [
                    "text",
                    "sentiment",
                    "confidence",
                    "timestamp"
                ]
            ].copy()

            display_df["confidence"] = (
                display_df["confidence"] * 100
            ).round(2).astype(str) + "%"

            display_df["timestamp"] = pd.to_datetime(
                display_df["timestamp"],
                utc=True
            ).dt.strftime(
                "%d-%m-%Y %H:%M:%S UTC"
            )

            display_df.columns = [
                "Review",
                "Sentiment",
                "Confidence",
                "Timestamp"
            ]

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.error(
                "Review history contains incomplete records."
            )

    else:

        st.info(
            "No reviews analysed yet. "
            "Enter a review above to get started!"
        )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "SentimentFlow | AI-Powered Sentiment Analysis "
    "| Built with Streamlit, FastAPI, Redis and Docker"
)
