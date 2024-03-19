import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from mlxtend.plotting import plot_decision_regions
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
# 
# Read the CSV file
csv_file = "csv/Post_processed.csv"
df = pd.read_csv(csv_file)

y_features = [ 'Results']
y = df[y_features]
x = df.drop(y_features, axis=1)


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)
# Create a Linear SVC model
model = SVC(kernel='linear', C=1.0)

# Train the model
model = model.fit(x_train_scaled, y_train)

# Make predictions on the test set
y_pred = model.predict(x_test_scaled)

print(y_pred)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Calculate precision
precision = precision_score(y_test, y_pred, average='weighted')
print("Precision:", precision)

# Calculate recall
recall = recall_score(y_test, y_pred, average='weighted')
print("Recall:", recall)

# Calculate F1 score
f1 = f1_score(y_test, y_pred, average='weighted')
print("F1 Score:", f1)

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# plt.figure(figsize=(8, 6))
# sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", xticklabels=['Predicted 0', 'Predicted 1'], yticklabels=['Actual 0', 'Actual 1'])
# plt.title("Confusion Matrix")
# plt.xlabel('Predicted Label')
# plt.ylabel('True Label')
#plt.show()

plt.plot(y_test, label='Actual (y_test)', marker='o')

# Plot the predicted values
plt.plot(y_pred, label='Predicted (y_pred)', marker='o')

# Add labels and title
plt.title('Actual vs Predicted Values')
plt.xlabel('Data Point')
plt.ylabel('Value')

# Add a legend
plt.legend()

# Show the plot
# plt.show()

# # Visualize the decision boundary
# plt.figure(figsize=(8, 6))

# # Plot the training points
# plt.scatter(x_train_scaled[:, 0], x_train_scaled[:, 1], c=y_train.values, cmap=plt.cm.Paired, edgecolors='k', marker='o', label='Training Points')

# # Plot the test points
# plt.scatter(x_test_scaled[:, 0], x_test_scaled[:, 1], c=y_test.values, cmap=plt.cm.Paired, edgecolors='k', marker='x', label='Test Points')

# # Plot the decision boundary
# ax = plt.gca()
# xlim = ax.get_xlim()
# ylim = ax.get_ylim()

# # Create grid to evaluate model
# xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 100), np.linspace(ylim[0], ylim[1], 100))
# Z = linear_svc.decision_function(np.c_[xx.ravel(), yy.ravel()])
# Z = Z.reshape(xx.shape)

# # Plot decision boundary and margins
# ax.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])
# ax.scatter(linear_svc.support_vectors_[:, 0], linear_svc.support_vectors_[:, 1], s=100, linewidth=1, facecolors='none', edgecolors='k', marker='o', label='Support Vectors')

# # Set plot labels
# plt.title('Linear Support Vector Classification')
# plt.xlabel('Feature 1 (Standardized)')
# plt.ylabel('Feature 2 (Standardized)')
# plt.legend()
# plt.show()

# model = BaggingClassifier(base_estimator=SVC(gamma='scale', C=1.0, kernel='rbf'), n_estimators=10, random_state=0)
# model.fit(x_train_scaled, y_train)
# model.score(x_test_scaled,y_test)

# # Make predictions on the test set
# y_pred = model.predict(x_test)

# # Calculate accuracy
# accuracy = accuracy_score(y_test, y_pred)
# print("Accuracy:", accuracy)

# # Calculate precision
# precision = precision_score(y_test, y_pred, average='weighted')
# print("Precision:", precision)

# # Calculate recall
# recall = recall_score(y_test, y_pred, average='weighted')
# print("Recall:", recall)

# # Calculate F1 score
# f1 = f1_score(y_test, y_pred, average='weighted')
# print("F1 Score:", f1)

# # Calculate confusion matrix
# cm = confusion_matrix(y_test, y_pred)
# print("Confusion Matrix:")
# print(cm)

# x_plot = ["Offensive_rating"] #,'Defensive_rating','Oreb','TO','EFG','FTA','Offensive_rating_away','Defensive_rating_away','Oreb_away','TO_away','EFG_away','FTA_away']
# y_plot = ["Results"]
# plt.figure(figsize=(8, 6))
# sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", xticklabels=['Predicted 0', 'Predicted 1'], yticklabels=['Actual 0', 'Actual 1'])
# plt.title("Confusion Matrix")
# plt.xlabel('Predicted Label')
# plt.ylabel('True Label')
# plt.show()