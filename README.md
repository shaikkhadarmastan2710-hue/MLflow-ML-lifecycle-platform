# MLflow Project Workflow

A small starter project that uses [MLflow](https://github.com/mlflow/mlflow),
an existing open-source platform, to manage a machine learning workflow.

## Flow
Prepare data -> Train -> Log runs -> Compare -> Register best model -> Predict

## Run
    pip install -r requirements.txt
    python train.py
    python predict.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Then open http://127.0.0.1:5000 to compare the runs.

## Files
- train.py: trains two models on the Iris dataset and registers the best one
- predict.py: loads the registered model and predicts one sample
- requirements.txt: Python packages
- Dockerfile: optional container run
