"""Prepare data, train two models, log them to MLflow, register the best one."""
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_NAME = "iris-classifier"

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("iris-demo")

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "logistic_regression": LogisticRegression(max_iter=500),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

best_accuracy, best_uri, best_name = -1.0, None, None
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))
        mlflow.log_params(model.get_params())
        mlflow.log_metric("accuracy", accuracy)
        info = mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle"
        )
        print(f"{name}: accuracy = {accuracy:.3f}")
        if accuracy > best_accuracy:
            best_accuracy, best_uri, best_name = accuracy, info.model_uri, name

version = mlflow.register_model(best_uri, MODEL_NAME)
mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version.version)
print(f"Registered {best_name} as {MODEL_NAME} version {version.version}")
