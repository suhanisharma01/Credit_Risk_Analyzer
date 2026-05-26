import os
import joblib
import pandas as pd
import numpy as np
import shap

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from openai import OpenAI

from io import BytesIO

from fastapi.responses import StreamingResponse

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)

load_dotenv()

client = OpenAI()
 
# Create FastAPI app
app = FastAPI(title="Credit Risk Analyzer API")

# Allow frontend to connect to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict this to your React URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model pipeline
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "models", "credit_risk_model.pkl")
model = joblib.load(model_path)

# Load cleaned dataset to provide background examples for SHAP
clean_data_path = os.path.join(
    script_dir,
    "processed",
    "german_credit_clean.csv"
)

clean_df = pd.read_csv(clean_data_path)

X_background = clean_df.drop("target", axis=1)

# Access the fitted steps stored in the saved pipeline
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Transform the background rows into the same numeric format used by the classifier
background_transformed = preprocessor.transform(X_background)

# Convert sparse output into a normal array if necessary
if hasattr(background_transformed, "toarray"):
    background_transformed = background_transformed.toarray()

# Retrieve readable feature names after one-hot encoding
feature_names = preprocessor.get_feature_names_out()

# Build a SHAP explainer for logistic regression
explainer = shap.LinearExplainer(
    classifier,
    background_transformed
)

class BorrowerInput(BaseModel):
    checking_account_status: str
    duration_months: int
    credit_history: str
    purpose: str
    credit_amount: float
    savings_account: str
    employment_since: str
    installment_rate: int
    personal_status_sex: str
    other_debtors: str
    residence_since: int
    property: str
    age: int
    other_installment_plans: str
    housing: str
    existing_credits: int
    job: str
    dependents: int
    telephone: str
    foreign_worker: str


def get_risk_level(probability):
    if probability < 0.25:
        return "Low Risk"
    elif probability < 0.55:
        return "Medium Risk"
    else:
        return "High Risk"


def get_recommendation(risk_level):
    if risk_level == "Low Risk":
        return "Approve"
    elif risk_level == "Medium Risk":
        return "Manual Review"
    else:
        return "Reject or Request More Documents"

def generate_application_flags(borrower):
    flags = []
    positive_factors = []

    # Checking account
    if borrower["checking_account_status"] == "less_than_0_DM":
        flags.append("Checking account balance is below 0 DM")
    elif borrower["checking_account_status"] == "no_checking_account":
        flags.append("No checking account information is available")
    elif borrower["checking_account_status"] == "greater_than_200_DM_or_salary_assignment":
        positive_factors.append("Strong checking account position")

    # Credit history
    if borrower["credit_history"] == "delay_in_past":
        flags.append("There has been a payment delay in the past")
    elif borrower["credit_history"] == "critical_account_or_other_credits":
        flags.append("Critical credit history or other existing credits reported")
    elif borrower["credit_history"] in ["no_credits_or_all_paid", "all_paid_at_this_bank"]:
        positive_factors.append("Positive previous credit repayment history")

    # Credit amount and duration
    if borrower["duration_months"] > 36:
        flags.append("Loan duration is longer than 36 months")

    if borrower["credit_amount"] > 5000:
        flags.append("Requested credit amount is relatively high")

    monthly_credit_burden = (
        borrower["credit_amount"] / borrower["duration_months"]
        if borrower["duration_months"] > 0
        else 0
    )

    if monthly_credit_burden > 250:
        flags.append("Estimated monthly credit burden is relatively high")

    # Savings
    if borrower["savings_account"] in ["less_than_100_DM", "unknown_or_no_savings"]:
        flags.append("Limited or unknown savings available")
    elif borrower["savings_account"] == "greater_than_1000_DM":
        positive_factors.append("Strong savings balance")

    # Employment
    if borrower["employment_since"] == "unemployed":
        flags.append("Applicant is unemployed")
    elif borrower["employment_since"] == "less_than_1_year":
        flags.append("Employment history is less than one year")
    elif borrower["employment_since"] == "greater_than_7_years":
        positive_factors.append("Long employment history")

    # Other installment plans
    if borrower["other_installment_plans"] in ["bank", "stores"]:
        flags.append("Applicant has another installment plan")

    # Housing / property
    if borrower["housing"] == "own":
        positive_factors.append("Applicant owns their housing")

    if borrower["property"] == "real_estate":
        positive_factors.append("Real estate property reported")
    elif borrower["property"] == "unknown_or_no_property":
        flags.append("No property information or property assets reported")

    # Guarantor
    if borrower["other_debtors"] == "guarantor":
        positive_factors.append("Guarantor is present")

    return flags, positive_factors

def generate_ai_summary(
    risk_probability_percent,
    risk_level,
    recommendation,
    increasing_risk_factors,
    reducing_risk_factors
):
    increasing_text = "\n".join(
        [
            f"- {factor['feature']}"
            for factor in increasing_risk_factors
        ]
    ) or "- No major increasing factors identified"

    reducing_text = "\n".join(
        [
            f"- {factor['feature']}"
            for factor in reducing_risk_factors
        ]
    ) or "- No major reducing factors identified"

    prompt = f"""
You are assisting a credit risk analyst.

Write a professional, concise explanation of a machine learning credit-risk assessment.

Important rules:
- Do not make a new lending decision.
- Do not invent borrower details.
- Do not mention SHAP or technical model terminology.
- State that this is a model-based assessment and requires human review where appropriate.
- Use only the information provided below.
- Write 3 to 5 sentences.

Model assessment:
- Bad credit risk score: {risk_probability_percent}%
- Risk category: {risk_level}
- Recommended action: {recommendation}

Factors increasing predicted risk:
{increasing_text}

Factors reducing predicted risk:
{reducing_text}
"""

    try:
        response = client.responses.create(
            model="gpt-5.4-mini",
            input=prompt
        )

        return response.output_text

    except Exception as error:
        print("AI summary generation failed:", error)

        return (
            f"The applicant is classified as {risk_level} with a model-estimated "
            f"bad credit risk score of {risk_probability_percent}%. "
            f"The recommended action is {recommendation}. "
            "The assessment should be reviewed together with the listed risk factors."
        )

def format_feature_name(feature_name):
    replacements = {
        "num__duration_months": "Loan duration",
        "num__credit_amount": "Credit amount",
        "num__installment_rate": "Installment rate",
        "num__residence_since": "Residence duration",
        "num__age": "Applicant age",
        "num__existing_credits": "Existing credits",
        "num__dependents": "Number of dependents",
        "num__credit_amount_per_month": "Estimated monthly credit burden",
        "num__young_borrower": "Applicant under 25",
        "num__high_credit_amount": "Credit amount above typical level",

        "cat__checking_account_status_less_than_0_DM":
            "Checking account balance below 0 DM",
        "cat__checking_account_status_0_to_200_DM":
            "Checking account balance between 0 and 200 DM",
        "cat__checking_account_status_greater_than_200_DM_or_salary_assignment":
            "Checking account balance above 200 DM / salary assignment",
        "cat__checking_account_status_no_checking_account":
            "No checking account",

        "cat__credit_history_delay_in_past":
            "Previous payment delay",
        "cat__credit_history_critical_account_or_other_credits":
            "Critical credit history / other credits",
        "cat__credit_history_existing_credits_paid":
            "Existing credits currently paid duly",
        "cat__credit_history_all_paid_at_this_bank":
            "Previous credits at this bank paid duly",
        "cat__credit_history_no_credits_or_all_paid":
            "No previous credits or all credits paid",

        "cat__savings_account_less_than_100_DM":
            "Savings below 100 DM",
        "cat__savings_account_unknown_or_no_savings":
            "Unknown or no savings account",
        "cat__savings_account_greater_than_1000_DM":
            "Savings above 1000 DM",

        "cat__employment_since_unemployed":
            "Unemployed",
        "cat__employment_since_less_than_1_year":
            "Employment under 1 year",
        "cat__employment_since_greater_than_7_years":
            "Employment over 7 years",

        "cat__housing_own": "Own housing",
        "cat__housing_rent": "Rented housing",

        "cat__property_real_estate": "Real estate property",
        "cat__property_unknown_or_no_property": "Unknown or no property",

        "cat__other_debtors_guarantor": "Guarantor present"
    }

    if feature_name in replacements:
        return replacements[feature_name]

    readable = feature_name.replace("num__", "").replace("cat__", "")
    readable = readable.replace("_", " ").title()
    return readable

def generate_shap_explanation(sample_df):
    # Transform the new applicant using the same fitted preprocessor
    transformed_sample = preprocessor.transform(sample_df)

    if hasattr(transformed_sample, "toarray"):
        transformed_sample = transformed_sample.toarray()

    # Calculate SHAP values for this applicant
    shap_values = explainer.shap_values(transformed_sample)

    # For a single applicant, take the first row
    applicant_values = shap_values[0]

    contributions = []

    for feature_name, impact in zip(feature_names, applicant_values):
        contributions.append({
            "feature": format_feature_name(feature_name),
            "impact": float(impact)
        })

    # Positive SHAP value pushes prediction toward bad credit risk / class 1
    increasing_risk = sorted(
        [item for item in contributions if item["impact"] > 0],
        key=lambda item: item["impact"],
        reverse=True
    )[:5]

    # Negative SHAP value pushes prediction away from bad credit risk
    reducing_risk = sorted(
        [item for item in contributions if item["impact"] < 0],
        key=lambda item: item["impact"]
    )[:5]

    return increasing_risk, reducing_risk

@app.get("/")
def home():
    return {
        "message": "Credit Risk Analyzer API is running"
    }

def create_assessment(data: BorrowerInput):
    borrower = data.model_dump()

    # Engineered features used during training
    borrower["credit_amount_per_month"] = (
        borrower["credit_amount"] / borrower["duration_months"]
        if borrower["duration_months"] > 0
        else 0
    )

    borrower["young_borrower"] = 1 if borrower["age"] < 25 else 0

    borrower["high_credit_amount"] = (
        1 if borrower["credit_amount"] > 2319.5 else 0
    )

    sample_df = pd.DataFrame([borrower])

    # Machine learning prediction
    prediction = int(model.predict(sample_df)[0])
    risk_probability = float(model.predict_proba(sample_df)[0][1])
    risk_probability_percent = round(risk_probability * 100, 2)

    risk_level = get_risk_level(risk_probability)
    recommendation = get_recommendation(risk_level)

    # Rule-based observations
    application_flags, positive_factors = generate_application_flags(borrower)

    # SHAP model explanation
    increasing_risk_factors, reducing_risk_factors = generate_shap_explanation(
        sample_df
    )

    # AI-generated explanation
    ai_summary = generate_ai_summary(
        risk_probability_percent=risk_probability_percent,
        risk_level=risk_level,
        recommendation=recommendation,
        increasing_risk_factors=increasing_risk_factors,
        reducing_risk_factors=reducing_risk_factors
    )

    result = {
        "prediction": prediction,
        "risk_probability": round(risk_probability, 4),
        "risk_probability_percent": risk_probability_percent,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "application_flags": application_flags,
        "positive_factors": positive_factors,
        "increasing_risk_factors": increasing_risk_factors,
        "reducing_risk_factors": reducing_risk_factors,
        "ai_summary": ai_summary
    }

    return borrower, result

def build_pdf_report(borrower, result):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=20,
        leading=26,
        textColor=colors.HexColor("#14213D"),
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        fontSize=10,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        fontSize=13,
        leading=18,
        textColor=colors.HexColor("#14213D"),
        spaceBefore=14,
        spaceAfter=8
    )

    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#334155")
    )

    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#64748B"),
        backColor=colors.HexColor("#F8FAFC"),
        borderPadding=8
    )

    story = []

    # Header
    story.append(Paragraph("Credit Risk Assessment Report", title_style))
    story.append(
        Paragraph(
            "AI-assisted educational credit risk analysis",
            subtitle_style
        )
    )

    # Risk summary
    story.append(Paragraph("Assessment Summary", heading_style))

    summary_data = [
        ["Risk Category", result["risk_level"]],
        ["Bad Credit Risk Score", f'{result["risk_probability_percent"]}%'],
        ["Recommendation", result["recommendation"]],
        [
            "Prediction",
            "Bad Credit Risk" if result["prediction"] == 1 else "Good Credit Risk"
        ]
    ]

    summary_table = Table(summary_data, colWidths=[6 * cm, 9 * cm])

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9)
    ]))

    story.append(summary_table)
    story.append(Spacer(1, 12))

    # Selected applicant inputs
    story.append(Paragraph("Applicant Information Used in Assessment", heading_style))

    # For a responsible portfolio demo, do not display sensitive fields
    displayed_inputs = [
        ["Age", str(borrower["age"])],
        ["Credit Amount", str(borrower["credit_amount"])],
        ["Loan Duration", f'{borrower["duration_months"]} months'],
        ["Checking Account Status", borrower["checking_account_status"]],
        ["Credit History", borrower["credit_history"]],
        ["Savings Account", borrower["savings_account"]],
        ["Employment History", borrower["employment_since"]],
        ["Housing", borrower["housing"]],
        ["Purpose", borrower["purpose"]]
    ]

    applicant_table = Table(displayed_inputs, colWidths=[6 * cm, 9 * cm])

    applicant_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(applicant_table)

    # Model factors increasing risk
    story.append(Paragraph("Factors Increasing Predicted Risk", heading_style))

    if result["increasing_risk_factors"]:
        increasing_rows = [["Factor", "Impact"]]

        for factor in result["increasing_risk_factors"]:
            increasing_rows.append([
                factor["feature"],
                f'+{factor["impact"]:.3f}'
            ])

        increasing_table = Table(increasing_rows, colWidths=[12 * cm, 3 * cm])

        increasing_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FFEDD5")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#9A3412")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#FED7AA")),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
        ]))

        story.append(increasing_table)
    else:
        story.append(Paragraph("No major increasing factors identified.", body_style))

    # Model factors reducing risk
    story.append(Paragraph("Factors Reducing Predicted Risk", heading_style))

    if result["reducing_risk_factors"]:
        reducing_rows = [["Factor", "Impact"]]

        for factor in result["reducing_risk_factors"]:
            reducing_rows.append([
                factor["feature"],
                f'{factor["impact"]:.3f}'
            ])

        reducing_table = Table(reducing_rows, colWidths=[12 * cm, 3 * cm])

        reducing_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DBEAFE")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1D4ED8")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BFDBFE")),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
        ]))

        story.append(reducing_table)
    else:
        story.append(Paragraph("No major reducing factors identified.", body_style))

    # AI summary
    story.append(Paragraph("AI Credit Analyst Summary", heading_style))
    story.append(Paragraph(result["ai_summary"], body_style))

    story.append(Spacer(1, 16))

    # Disclaimer
    disclaimer = (
        "Disclaimer: This report is generated for educational and portfolio "
        "demonstration purposes only. It explains a machine learning model output "
        "and does not represent a final lending decision. Any real credit assessment "
        "would require human review, legal compliance checks, fairness testing and "
        "appropriate credit policy controls."
    )

    story.append(Paragraph(disclaimer, disclaimer_style))

    document.build(story)

    buffer.seek(0)
    return buffer

@app.post("/predict")
def predict_credit_risk(data: BorrowerInput):
    borrower, result = create_assessment(data)
    return result

@app.post("/report")
def download_credit_report(data: BorrowerInput):
    borrower, result = create_assessment(data)

    pdf_buffer = build_pdf_report(borrower, result)

    headers = {
        "Content-Disposition": 'attachment; filename="credit_risk_assessment_report.pdf"'
    }

    return StreamingResponse(
        pdf_buffer,
        media_type="application/pdf",
        headers=headers
    )