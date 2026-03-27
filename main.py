import pandas as pd

# CSV file load
df = pd.read_csv("student.csv")

# First 5 rows
print(df.head())

# Data info
print(df.info())


import matplotlib.pyplot as plt

# Graph: Study Hours vs Final Score
plt.scatter(df['hours_studied'], df['final_score'])

plt.xlabel("Study Hours")
plt.ylabel("Final Score")
plt.title("Study Hours vs Marks")

plt.show(block=False)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Input & Output separate
X = df.drop("final_score", axis=1)
y = df["final_score"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model create
model = RandomForestRegressor()

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predictions:", predictions)

from sklearn.metrics import mean_squared_error

error = mean_squared_error(y_test, predictions)

print("Error:", error)


import numpy as np

# New student data
new_student = pd.DataFrame([[6, 85, 75, 7]],
columns=["hours_studied", "attendance", "previous_marks", "sleep_hours"])
# hours, attendance, previous_marks, sleep

result = model.predict(new_student)

print("Predicted Marks:", result[0])