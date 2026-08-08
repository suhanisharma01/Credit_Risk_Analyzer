import axios from "axios";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function predictCreditRisk(formData) {
  const response = await axios.post(`${API_BASE_URL}/predict`, formData);
  return response.data;
}

export async function downloadCreditReport(formData) {
  const response = await axios.post(
    `${API_BASE_URL}/report`,
    formData,
    {
      responseType: "blob",
    }
  );

  const pdfBlob = new Blob([response.data], {
    type: "application/pdf",
  });

  const downloadUrl = window.URL.createObjectURL(pdfBlob);

  const link = document.createElement("a");
  link.href = downloadUrl;
  link.download = "credit_risk_assessment_report.pdf";
  document.body.appendChild(link);
  link.click();
  link.remove();

  window.URL.revokeObjectURL(downloadUrl);
}