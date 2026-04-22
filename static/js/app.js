const form = document.getElementById("loan-form");
const formMessage = document.getElementById("form-message");
const decisionTitle = document.getElementById("decision-title");
const riskBadge = document.getElementById("risk-badge");
const approvalValue = document.getElementById("approval-value");
const riskValue = document.getElementById("risk-value");
const approvalBar = document.getElementById("approval-bar");
const riskBar = document.getElementById("risk-bar");
const actionText = document.getElementById("action-text");
const submitButton = document.getElementById("submit-button");

function percentage(value) {
    return `${(value * 100).toFixed(1)}%`;
}

function updateBadge(category) {
    riskBadge.className = "badge";
    riskBadge.classList.add(category.toLowerCase());
    riskBadge.textContent = `${category} Risk`;
}

function setLoadingState(isLoading) {
    submitButton.disabled = isLoading;
    submitButton.firstElementChild.textContent = isLoading ? "Assessing..." : "Assess Application";
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    formMessage.textContent = "";
    setLoadingState(true);

    const formData = new FormData(form);
    const payload = Object.fromEntries(formData.entries());

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });

        const result = await response.json();

        if (!response.ok) {
            const firstError = Object.values(result.errors || {})[0] || result.message || "Assessment failed.";
            formMessage.textContent = firstError;
            return;
        }

        const prediction = result.prediction;
        decisionTitle.textContent = `Approval probability: ${percentage(prediction.approval_probability)}`;
        approvalValue.textContent = percentage(prediction.approval_probability);
        riskValue.textContent = percentage(prediction.risk_probability);
        approvalBar.style.width = percentage(prediction.approval_probability);
        riskBar.style.width = percentage(prediction.risk_probability);
        actionText.textContent = prediction.recommended_action;
        updateBadge(prediction.risk_category);
    } catch (_error) {
        formMessage.textContent = "Unable to reach the prediction service.";
    } finally {
        setLoadingState(false);
    }
});
