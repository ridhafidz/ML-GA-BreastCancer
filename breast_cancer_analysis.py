import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load the dataset
data = pd.read_csv('breast_cancer.csv')

# Display basic info
print("Dataset shape:", data.shape)
print("Columns:", list(data.columns))
print("Diagnosis distribution:")
print(data['diagnosis'].value_counts())

# Preprocess
# Encode diagnosis: M=1 (Malignant), B=0 (Benign)
data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})

# Drop id and Unnamed: 32 columns as they are not useful for prediction
data = data.drop(['id', 'Unnamed: 32'], axis=1)

# Check for missing values
print("Missing values per column:")
print(data.isnull().sum())

# Features and target
X = data.drop('diagnosis', axis=1)
y = data['diagnosis']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Predict on test set
y_pred = model.predict(X_test_scaled)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Save the model and scaler for Flask app
joblib.dump(model, 'breast_cancer_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and scaler saved successfully.")
