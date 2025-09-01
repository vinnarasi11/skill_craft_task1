# house_price_prediction.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("data.csv")

# 2. Explore dataset
print("First 5 rows of dataset:")
print(df.head())
print("\nDataset Info:")
print(df.info())

# 3. Select features (X) and target (y)
# Make sure your dataset has these column names: 'sqft', 'bedrooms', 'bathrooms', 'price'
X = df[['sqft_living', 'bedrooms', 'bathrooms']]  # Features
y = df['price']                            # Target

# 4. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
print("\nModel Performance:")
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# 8. Example prediction for a new house
# Example: 2000 sqft, 3 bedrooms, 2 bathrooms
new_house = [[2000, 3, 2]]
predicted_price = model.predict(new_house)
print("\nPredicted Price for new house (2000 sqft, 3 bed, 2 bath):", predicted_price[0])