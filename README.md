# DataFlow AI

## Real-Time Energy Demand Forecasting and Intelligent MLOps Platform

DataFlow AI is an end-to-end energy consumption forecasting platform designed to demonstrate modern data engineering, machine learning, and MLOps practices.

## Objectives

- Historical electricity consumption data ingestion.
- Weather data integration.
- Real-time streaming using Apache Kafka.
- ETL and Medallion Architecture (Bronze, Silver, Gold).
- Data quality validation.
- Forecasting model development and comparison.
- MLflow experiment tracking and model registry.
- FastAPI model serving.
- Streamlit monitoring dashboard.
- Model and data drift monitoring.
- Automated retraining and CI/CD.

## Technology Stack

- Python
- Apache Kafka
- PostgreSQL
- Pandas and NumPy
- Scikit-learn and XGBoost
- PyTorch
- MLflow
- FastAPI
- Streamlit
- Docker
- GitHub Actions

## Model Training Environment

All machine learning model training, tuning, and evaluation will be performed in Google Colab.

The local development environment will handle data engineering, model tracking, inference, APIs, dashboards, and monitoring.

## Project Status

Phase 1: Environment and project setup.

## Dataset

Primary dataset: Open Power System Data (OPSD).

Weather data: Open-Meteo Historical Weather API.

## Disclaimer

Historical data replay will be used to simulate real-time streaming unless a live utility data source is integrated.
