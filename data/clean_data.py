import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
import joblib
import os


columns = [
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_since",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "target"
]

df = pd.read_csv(
    "data/german.data",
    sep=" ",
    header=None,
    names=columns
)

print(df.head())
print(df.info())

df["target"] = df["target"].map({
    1: 0,   # good credit risk
    2: 1    # bad credit risk
})

checking_account_map = {
    "A11": "less_than_0_DM",
    "A12": "0_to_200_DM",
    "A13": "greater_than_200_DM_or_salary_assignment",
    "A14": "no_checking_account"
}

credit_history_map = {
    "A30": "no_credits_or_all_paid",
    "A31": "all_paid_at_this_bank",
    "A32": "existing_credits_paid",
    "A33": "delay_in_past",
    "A34": "critical_account_or_other_credits"
}

purpose_map = {
    "A40": "new_car",
    "A41": "used_car",
    "A42": "furniture_equipment",
    "A43": "radio_television",
    "A44": "domestic_appliances",
    "A45": "repairs",
    "A46": "education",
    "A47": "vacation",
    "A48": "retraining",
    "A49": "business",
    "A410": "others"
}

savings_map = {
    "A61": "less_than_100_DM",
    "A62": "100_to_500_DM",
    "A63": "500_to_1000_DM",
    "A64": "greater_than_1000_DM",
    "A65": "unknown_or_no_savings"
}

employment_map = {
    "A71": "unemployed",
    "A72": "less_than_1_year",
    "A73": "1_to_4_years",
    "A74": "4_to_7_years",
    "A75": "greater_than_7_years"
}

personal_status_map = {
    "A91": "male_divorced_separated",
    "A92": "female_divorced_separated_married",
    "A93": "male_single",
    "A94": "male_married_widowed",
    "A95": "female_single"
}

other_debtors_map = {
    "A101": "none",
    "A102": "co_applicant",
    "A103": "guarantor"
}

property_map = {
    "A121": "real_estate",
    "A122": "savings_agreement_or_life_insurance",
    "A123": "car_or_other_property",
    "A124": "unknown_or_no_property"
}

other_installment_map = {
    "A141": "bank",
    "A142": "stores",
    "A143": "none"
}

housing_map = {
    "A151": "rent",
    "A152": "own",
    "A153": "free"
}

job_map = {
    "A171": "unemployed_unskilled_non_resident",
    "A172": "unskilled_resident",
    "A173": "skilled_employee",
    "A174": "management_or_self_employed"
}

telephone_map = {
    "A191": "none",
    "A192": "yes"
}

foreign_worker_map = {
    "A201": "yes",
    "A202": "no"
}

df["checking_account_status"] = df["checking_account_status"].map(checking_account_map)
df["credit_history"] = df["credit_history"].map(credit_history_map)
df["purpose"] = df["purpose"].map(purpose_map)
df["savings_account"] = df["savings_account"].map(savings_map)
df["employment_since"] = df["employment_since"].map(employment_map)
df["personal_status_sex"] = df["personal_status_sex"].map(personal_status_map)
df["other_debtors"] = df["other_debtors"].map(other_debtors_map)
df["property"] = df["property"].map(property_map)
df["other_installment_plans"] = df["other_installment_plans"].map(other_installment_map)
df["housing"] = df["housing"].map(housing_map)
df["job"] = df["job"].map(job_map)
df["telephone"] = df["telephone"].map(telephone_map)
df["foreign_worker"] = df["foreign_worker"].map(foreign_worker_map)

print(df.head())

print(df.isnull().sum())

'''
credit_amount_per_month:
Shows how heavy the monthly loan burden may be.

young_borrower:
Younger borrowers may have less credit history.

high_credit_amount:
Flags loans above the median loan amount.
'''

df["credit_amount_per_month"] = df["credit_amount"] / df["duration_months"]

df["young_borrower"] = df["age"].apply(lambda x: 1 if x < 25 else 0)

df["high_credit_amount"] = df["credit_amount"].apply(lambda x: 1 if x > df["credit_amount"].median() else 0)


os.makedirs("processed", exist_ok=True)

df.to_csv("processed/german_credit_clean.csv", index=False)

print("Clean data saved successfully!")
print(df.head())
print(df.shape)