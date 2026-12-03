import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Load the dataset
data = pd.read_csv('C:/Users/Bindhu/Desktop/mlproject/prog1.csv')  # Make sure this path is correct

# Correct feature names
features = ['temperature', 'hour', 'weekday', 'station_load', 'energy_demand', 'traffic_level']
X = data[features]
y = data['optimize']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))