# Project 2: Data Classification Using AI
# Dataset: Iris Flowers (3 types, 150 samples)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the dataset
data = load_iris()
X = data.data    # measurements (input)
y = data.target  # flower type (output/label)

# Step 2: Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 3: Train the classifier
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Step 4: Test the model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# Step 5: Show results
print("===== Data Classification Results =====")
print(f"Total test samples: {len(y_test)}")
print(f"Correct predictions: {sum(predictions == y_test)}")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("=======================================")