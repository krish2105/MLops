# import mlflow
import logging
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split  
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Logging configuration
logging.basicConfig(
level=logging.INFO,
format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
handlers = 
[   logging.FileHandler('training.log'),
    logging.StreamHandler()
]
)


# Set the MLflow tracking URI to point to your server
# mlflow.set_tracking_uri("http://localhost:5000")

logging.info("Starting Loading Data")

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

logging.info("Data Loaded Successfully and Split into Train and Test Sets")

# with mlflow.start_run():

model  = RandomForestClassifier() 
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
#mlflow.log_metric("accuracy", accuracy)
logging.info(f"Model trained with accuracy: {accuracy}")
