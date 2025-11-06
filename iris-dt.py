import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import dagshub

dagshub.init(repo_owner='kunal15cr', repo_name='mlflow-dagsshub-del', mlflow=True)

import mlflow
with mlflow.start_run():
  mlflow.log_param('parameter name', 'value')
  mlflow.log_metric('metric name', 1)
# Explicitly set local tracking directory
mlflow.set_tracking_uri('https://dagshub.com/kunal15cr/mlflow-dagsshub-del.mlflow')

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

max_depth = 5

mlflow.set_experiment("iris-dt")

with mlflow.start_run(run_name="DecisionTreeClassifier"):
    dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    dt.fit(X_train, y_train)

    y_pred = dt.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    

    print(f"Accuracy: {accuracy}")

    mlflow.log_param("max_depth", max_depth)
   
    mlflow.log_metric("accuracy", accuracy)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')

    mlflow.set_tag("auther", "Kunal")
    mlflow.set_tag("model", "DecisionTreeClassifier")

    cm_image_path = "confusion_matrix.png"
    plt.savefig(cm_image_path)
    mlflow.log_artifact(cm_image_path)
    mlflow.sklearn.log_model(dt, "decision_tree_model")
