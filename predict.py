"""Load the registered model and predict one sample."""
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/iris-classifier@champion")

sample = [[5.1, 3.5, 1.4, 0.2]]
names = ["setosa", "versicolor", "virginica"]
print("Prediction:", names[model.predict(sample)[0]])
