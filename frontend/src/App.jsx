import { useState } from "react";
import { predictCreditRisk, downloadCreditReport } from "./api";
import "./App.css";

function App() {
  const [formData, setFormData] = useState({
    checking_account_status: "less_than_0_DM",
    duration_months: 24,
    credit_history: "existing_credits_paid",
    purpose: "new_car",
    credit_amount: 5000,
    savings_account: "less_than_100_DM",
    employment_since: "1_to_4_years",
    installment_rate: 3,
    personal_status_sex: "male_single",
    other_debtors: "none",
    residence_since: 2,
    property: "car_or_other_property",
    age: 28,
    other_installment_plans: "none",
    housing: "own",
    existing_credits: 1,
    job: "skilled_employee",
    dependents: 1,
    telephone: "none",
    foreign_worker: "yes",
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [downloading, setDownloading] = useState(false);

  function handleChange(e) {
    const { name, value, type } = e.target;

    setFormData({
      ...formData,
      [name]: type === "number" ? Number(value) : value,
    });
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setResult(null);

    try {
      const data = await predictCreditRisk(formData);
      setResult(data);
    } catch (error) {
      console.error(error);
      alert("Error connecting to backend. Make sure FastAPI is running.");
    } finally {
      setLoading(false);
    }
  }

  async function handleDownloadReport() {
  setDownloading(true);

  try {
    await downloadCreditReport(formData);
  } catch (error) {
    console.error(error);
    alert("Could not download report. Make sure the /report backend endpoint is working.");
  } finally {
    setDownloading(false);
  }
}

  function getRiskClass(riskLevel) {
    if (!riskLevel) return "";
    return riskLevel.toLowerCase().replaceAll(" ", "-");
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Credit Risk Analyzer</h1>
          <p>Predict borrower default risk using a trained machine learning model.</p>
        </div>
      </header>

      <main className="layout">
        <section className="card form-card">
          <h2>Borrower Details</h2>

          <form onSubmit={handleSubmit} className="form-grid">
            <div className="form-group">
              <label>Checking Account Status</label>
              <select
                name="checking_account_status"
                value={formData.checking_account_status}
                onChange={handleChange}
              >
                <option value="less_than_0_DM">Less than 0 DM</option>
                <option value="0_to_200_DM">0 to 200 DM</option>
                <option value="greater_than_200_DM_or_salary_assignment">
                  Greater than 200 DM / Salary Assignment
                </option>
                <option value="no_checking_account">No Checking Account</option>
              </select>
            </div>

            <div className="form-group">
              <label>Duration Months</label>
              <input
                type="number"
                name="duration_months"
                value={formData.duration_months}
                onChange={handleChange}
              />
            </div>

            <div className="form-group">
              <label>Credit History</label>
              <select
                name="credit_history"
                value={formData.credit_history}
                onChange={handleChange}
              >
                <option value="no_credits_or_all_paid">No Credits / All Paid</option>
                <option value="all_paid_at_this_bank">All Paid at This Bank</option>
                <option value="existing_credits_paid">Existing Credits Paid</option>
                <option value="delay_in_past">Delay in Past</option>
                <option value="critical_account_or_other_credits">
                  Critical Account / Other Credits
                </option>
              </select>
            </div>

            <div className="form-group">
              <label>Purpose</label>
              <select name="purpose" value={formData.purpose} onChange={handleChange}>
                <option value="new_car">New Car</option>
                <option value="used_car">Used Car</option>
                <option value="furniture_equipment">Furniture / Equipment</option>
                <option value="radio_television">Radio / Television</option>
                <option value="domestic_appliances">Domestic Appliances</option>
                <option value="repairs">Repairs</option>
                <option value="education">Education</option>
                <option value="vacation">Vacation</option>
                <option value="retraining">Retraining</option>
                <option value="business">Business</option>
                <option value="others">Others</option>
              </select>
            </div>

            <div className="form-group">
              <label>Credit Amount</label>
              <input
                type="number"
                name="credit_amount"
                value={formData.credit_amount}
                onChange={handleChange}
              />
            </div>

            <div className="form-group">
              <label>Savings Account</label>
              <select
                name="savings_account"
                value={formData.savings_account}
                onChange={handleChange}
              >
                <option value="less_than_100_DM">Less than 100 DM</option>
                <option value="100_to_500_DM">100 to 500 DM</option>
                <option value="500_to_1000_DM">500 to 1000 DM</option>
                <option value="greater_than_1000_DM">Greater than 1000 DM</option>
                <option value="unknown_or_no_savings">Unknown / No Savings</option>
              </select>
            </div>

            <div className="form-group">
              <label>Employment Since</label>
              <select
                name="employment_since"
                value={formData.employment_since}
                onChange={handleChange}
              >
                <option value="unemployed">Unemployed</option>
                <option value="less_than_1_year">Less than 1 Year</option>
                <option value="1_to_4_years">1 to 4 Years</option>
                <option value="4_to_7_years">4 to 7 Years</option>
                <option value="greater_than_7_years">Greater than 7 Years</option>
              </select>
            </div>

            <div className="form-group">
              <label>Installment Rate</label>
              <input
                type="number"
                name="installment_rate"
                value={formData.installment_rate}
                onChange={handleChange}
              />
            </div>

            <div className="form-group">
              <label>Personal Status / Sex</label>
              <select
                name="personal_status_sex"
                value={formData.personal_status_sex}
                onChange={handleChange}
              >
                <option value="male_divorced_separated">Male Divorced / Separated</option>
                <option value="female_divorced_separated_married">
                  Female Divorced / Separated / Married
                </option>
                <option value="male_single">Male Single</option>
                <option value="male_married_widowed">Male Married / Widowed</option>
                <option value="female_single">Female Single</option>
              </select>
            </div>

            <div className="form-group">
              <label>Other Debtors</label>
              <select
                name="other_debtors"
                value={formData.other_debtors}
                onChange={handleChange}
              >
                <option value="none">None</option>
                <option value="co_applicant">Co-applicant</option>
                <option value="guarantor">Guarantor</option>
              </select>
            </div>

            <div className="form-group">
              <label>Residence Since</label>
              <input
                type="number"
                name="residence_since"
                value={formData.residence_since}
                onChange={handleChange}
              />
            </div>

            <div className="form-group">
              <label>Property</label>
              <select name="property" value={formData.property} onChange={handleChange}>
                <option value="real_estate">Real Estate</option>
                <option value="savings_agreement_or_life_insurance">
                  Savings Agreement / Life Insurance
                </option>
                <option value="car_or_other_property">Car or Other Property</option>
                <option value="unknown_or_no_property">Unknown / No Property</option>
              </select>
            </div>

            <div className="form-group">
              <label>Age</label>
              <input
                type="number"
                name="age"
                value={formData.age}
                onChange={handleChange}
              />
            </div>

            <div className="form-group">
              <label>Other Installment Plans</label>
              <select
                name="other_installment_plans"
                value={formData.other_installment_plans}
                onChange={handleChange}
              >
                <option value="bank">Bank</option>
                <option value="stores">Stores</option>
                <option value="none">None</option>
              </select>
            </div>

            <div className="form-group">
              <label>Housing</label>
              <select name="housing" value={formData.housing} onChange={handleChange}>
                <option value="rent">Rent</option>
                <option value="own">Own</option>
                <option value="free">Free</option>
              </select>
            </div>

            <div className="form-group">
              <label>Existing Credits</label>
              <input
                type="number"
                name="existing_credits"
                value={formData.existing_credits}
                onChange={handleChange}
              />
            </div>

            <div className="form-group">
              <label>Job</label>
              <select name="job" value={formData.job} onChange={handleChange}>
                <option value="unemployed_unskilled_non_resident">
                  Unemployed / Unskilled Non-resident
                </option>
                <option value="unskilled_resident">Unskilled Resident</option>
                <option value="skilled_employee">Skilled Employee</option>
                <option value="management_or_self_employed">
                  Management / Self-employed
                </option>
              </select>
            </div>

            <div className="form-group">
              <label>Dependents</label>
              <input
                type="number"
                name="dependents"
                value={formData.dependents}
                onChange={handleChange}
              />
            </div>

            <div className="form-group">
              <label>Telephone</label>
              <select
                name="telephone"
                value={formData.telephone}
                onChange={handleChange}
              >
                <option value="none">None</option>
                <option value="yes">Yes</option>
              </select>
            </div>

            <div className="form-group">
              <label>Foreign Worker</label>
              <select
                name="foreign_worker"
                value={formData.foreign_worker}
                onChange={handleChange}
              >
                <option value="yes">Yes</option>
                <option value="no">No</option>
              </select>
            </div>

            <button type="submit" className="analyze-btn">
              {loading ? "Analyzing..." : "Analyze Credit Risk"}
            </button>
          </form>
        </section>

        <section className="card result-card">
          <h2>Risk Result</h2>

          {!result && (
            <div className="empty-state">
              <p>Fill in borrower details and click analyze.</p>
            </div>
          )}

          {result && (
            <>
              <div className={`risk-badge ${getRiskClass(result.risk_level)}`}>
                {result.risk_level}
              </div>

              <div className="probability-circle">
                <span>{result.risk_probability_percent}%</span>
                <p>Default Probability</p>
              </div>

              <div className="result-row">
                <span>Prediction</span>
                <strong>
                  {result.prediction === 1 ? "Bad Credit Risk" : "Good Credit Risk"}
                </strong>
              </div>

              <div className="result-row">
                <span>Recommendation</span>
                <strong>{result.recommendation}</strong>
              </div>

             <div className="factor-section">
                <h3>Application Flags</h3>

                {result.application_flags.length > 0 ? (
                  <ul className="flag-list">
                    {result.application_flags.map((flag, index) => (
                      <li key={index} className="flag-item">
                        {flag}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="no-factors">No major application flags identified.</p>
                )}
              </div>

            <div className="factor-section">
              <h3>Positive Factors</h3>

              {result.positive_factors.length > 0 ? (
                <ul className="positive-list">
                  {result.positive_factors.map((factor, index) => (
                    <li key={index} className="positive-item">
                      {factor}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="no-factors">No notable positive factors identified.</p>
              )}
            </div> 

            <div className="factor-section">
                      <h3>Model Factors Increasing Risk</h3>
                      <p className="section-note">
                        These factors pushed the trained model toward a higher bad-credit-risk score.
                      </p>

                      {result.increasing_risk_factors.length > 0 ? (
                        <ul className="shap-list">
                          {result.increasing_risk_factors.map((factor, index) => (
                            <li key={index} className="shap-risk-item">
                              <span>{factor.feature}</span>
                              <strong>+{factor.impact.toFixed(3)}</strong>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="no-factors">No significant increasing factors found.</p>
                      )}
                    </div>

          <div className="factor-section">
            <h3>Model Factors Reducing Risk</h3>
            <p className="section-note">
              These factors pushed the trained model toward a lower bad-credit-risk score.
            </p>

            {result.reducing_risk_factors.length > 0 ? (
              <ul className="shap-list">
                {result.reducing_risk_factors.map((factor, index) => (
                  <li key={index} className="shap-positive-item">
                    <span>{factor.feature}</span>
                    <strong>{factor.impact.toFixed(3)}</strong>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="no-factors">No significant reducing factors found.</p>
            )}
          </div>

          <div className="ai-summary">
              <div className="ai-summary-header">
                <h3>AI Credit Analyst Summary</h3>
                <span>Generated Explanation</span>
              </div>

              <p>{result.ai_summary}</p>

              <div className="disclaimer">
                This summary explains the model output and is not a final lending decision.
              </div>
            </div>

          <button
            type="button"
            className="download-btn"
            onClick={handleDownloadReport}
            disabled={downloading}
          >
            {downloading ? "Generating Report..." : "Download Assessment Report"}
          </button>

          <div className="project-disclaimer">
              Educational portfolio project only. This system demonstrates machine learning
              risk prediction and explainability and must not be used for real lending decisions.
            </div>

            </>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
