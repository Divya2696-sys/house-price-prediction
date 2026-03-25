import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("data.csv")

print("Dataset:")
print(data)

# Features and target
X = data[["Area", "Bedrooms"]]
y = data["Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Prediction
prediction = model.predict([[1600, 3]])
print("\nPredicted price for 1600 sqft, 3 bedrooms:", prediction[0])

# Visualization (Area vs Price)
plt.scatter(data["Area"], data["Price"], color="blue")
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Price Prediction")

plt.show()