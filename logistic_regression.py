import pandas as pd
from skitlearn import model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

csv_file = "csv/Post_processed.csv"

df = pd.read_csv(csv_file)
y_features = [ 'Results']
y = df[y_features]

x = df.drop(y_features, axis=1)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)

model = LogisticRegression()

model.fit(x_train,y_train)

accuracy = model.score(x_test,y_test)

#pred = model.predict(115.5, 117.0, 31.5, 12.7, 53.3, 0.239, 45.9, 36.7, 37.0, 2.03, 98.89, 110.0, 120.8, 27.8, 13.9, 52.8, 0.216, 45.9, 35.9, 32.2, 1.78, 99.00)
print(y)
# print("Accuracy 2:")
# print(accuracy)
# print(model.predict_proba(x_test))