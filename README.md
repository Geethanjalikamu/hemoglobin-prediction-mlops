# Hemoglobin Prediction Using Multi-Wavelength PPG Signals

## Project Overview

This project predicts Hemoglobin concentration (g/dL) using Photoplethysmography (PPG) signal features extracted from Green, Red, and Infrared LEDs.

The project demonstrates a complete Machine Learning and MLOps pipeline including data preprocessing, model training, hyperparameter tuning, experiment tracking, API development, containerization, and version control.

---

## Dataset

* Total Samples: 60 Patients
* Target Variable:

  * Hemoglobin (g/dL)

### Features Used

| Feature    | Description                         |
| ---------- | ----------------------------------- |
| Green_P2P  | Green LED Peak-to-Peak Amplitude    |
| Green_ACDC | Green LED AC/DC Ratio               |
| Red_P2P    | Red LED Peak-to-Peak Amplitude      |
| Red_ACDC   | Red LED AC/DC Ratio                 |
| IR_P2P     | Infrared LED Peak-to-Peak Amplitude |
| IR_ACDC    | Infrared LED AC/DC Ratio            |

---

## Data Split

* Training Set: 70%
* Validation Set: 15%
* Testing Set: 15%

---

## Models Evaluated

| Model                           | Performance |
| ------------------------------- | ----------- |
| Linear Regression               | Evaluated   |
| Ridge Regression                | Evaluated   |
| Support Vector Regression (SVR) | Evaluated   |
| Random Forest Regressor         | Best Model  |

---
## Results

| Model | R² Score |
|---------|---------|
| Linear Regression | -19.87 |
| Ridge Regression | -19.53 |
| SVR | 0.17 |
| Random Forest | 0.34 |

Best Model: Random Forest Regressor

Tuned Random Forest Cross-Validation R²:
- Mean R² = 0.37
- Best R² = 0.44

## Hyperparameter Tuning

Random Forest was optimized using GridSearchCV.

Best Parameters:

* n_estimators = 200
* min_samples_leaf = 3
* min_samples_split = 2
* max_depth = None

---

## Feature Importance

Feature ranking obtained from Random Forest:

1. Red_P2P
2. Green_P2P
3. IR_P2P
4. IR_ACDC
5. Green_ACDC
6. Red_ACDC

---

## MLflow Tracking

MLflow was used for:

* Experiment Tracking
* Parameter Logging
* Metric Logging
* Model Management

Run:

```bash
mlflow ui
```

---

## FastAPI Deployment

Run:

```bash
uvicorn main:app --reload
```

Swagger UI:

```text
http://localhost:8000/docs
```

---
## API Endpoints

GET /

POST /predict
example:
{
  "Green_P2P": 51.17,
  "Green_ACDC": 0.05,
  "Red_P2P": 50.14,
  "Red_ACDC": 0.12,
  "IR_P2P": 45.11,
  "IR_ACDC": 0.14
}
{
  "Predicted_Hemoglobin": 14.15
}

## Docker Deployment

Build:

```bash
docker build -t hemoglobin-api .
```

Run:

```bash
docker run -p 8000:8000 hemoglobin-api
```

---

## Project Structure

```text
hemoglobin_week1
│
├── artifacts/
├── models/
├── src/
├── app.py
├── main.py
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Technologies Used

* Python
* Pandas
* Scikit-Learn
* FastAPI
* Flask
* MLflow
* Docker
* Git
* GitHub

---

## Future Work

* Multi-output prediction:

  * Hemoglobin
  * Stiffness Index

* Larger dataset collection

* Cloud deployment

* CI/CD integration

```
```
