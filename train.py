import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# 1. Load your exact CSV file
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn (1).csv')

# 2. Fix the TotalCharges column (it has empty spaces causing it to read as text)
df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# 3. Convert Churn from Yes/No to 1/0 numbers
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 4. Pick out the core columns we want our model to learn from
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
cat_cols = ['Contract', 'PaymentMethod', 'TechSupport']

X = df[num_cols + cat_cols]
y = df['Churn']

# 5. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 6. Preprocessing setup (Scaling numbers and turning text into columns)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

# 7. Apply preprocessing transformations to our data split
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 8. Train a straightforward Random Forest model
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
model.fit(X_train_processed, y_train)

# 9. Quick check to see how the model performed
y_pred = model.predict(X_test_processed)
print(f"Test Set Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 10. Save the preprocessor and the model to files using pickle
with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Saved 'preprocessor.pkl' and 'model.pkl' successfully!")