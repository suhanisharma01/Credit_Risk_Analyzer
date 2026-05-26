'''
1. Load the saved model
2. Accept borrower details
3. Convert details into a DataFrame
4. Predict default probability
5. Convert probability into Low / Medium / High risk
6. Print the final result
'''

import joblib
import pandas as pd
import os

# Get current project directory
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load saved model
model_path = os.path.join(script_dir, "models", "credit_risk_model.pkl")
model = joblib.load(model_path)

# Sample borrower data
sample_borrower = {
    "checking_account_status": "less_than_0_DM",
    "duration_months": 24,
    "credit_history": "existing_credits_paid",
    "purpose": "new_car",
    "credit_amount": 5000,
    "savings_account": "less_than_100_DM",
    "employment_since": "1_to_4_years",
    "installment_rate": 3,
    "personal_status_sex": "male_single",
    "other_debtors": "none",
    "residence_since": 2,
    "property": "car_or_other_property",
    "age": 28,
    "other_installment_plans": "none",
    "housing": "own",
    "existing_credits": 1,
    "job": "skilled_employee",
    "dependents": 1,
    "telephone": "none",
    "foreign_worker": "yes"
}

# Add engineered features
sample_borrower["credit_amount_per_month"] = (
    sample_borrower["credit_amount"] / sample_borrower["duration_months"]
)

sample_borrower["young_borrower"] = 1 if sample_borrower["age"] < 25 else 0

# Use the same median rule from training phase
sample_borrower["high_credit_amount"] = 1 if sample_borrower["credit_amount"] > 2319.5 else 0 

# Convert to DataFrame
sample_df = pd.DataFrame([sample_borrower])

# Make prediction
prediction = model.predict(sample_df)[0]
probability = model.predict_proba(sample_df)[0][1]

# Convert probability into risk level
if probability < 0.25:
    risk_level = "Low Risk"
elif probability < 0.55:
    risk_level = "Medium Risk"
else:
    risk_level = "High Risk"

# Recommendation
if risk_level == "Low Risk":
    recommendation = "Approve"
elif risk_level == "Medium Risk":
    recommendation = "Manual Review"
else:
    recommendation = "Reject or Request More Documents"

print("Prediction:", prediction)
print("Default Probability:", round(probability * 100, 2), "%")
print("Risk Level:", risk_level)
print("Recommendation:", recommendation)