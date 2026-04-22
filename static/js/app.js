const form = document.getElementById("loan-form");
const formMessage = document.getElementById("form-message");
const decisionTitle = document.getElementById("decision-title");
const riskBadge = document.getElementById("risk-badge");
const approvalValue = document.getElementById("approval-value");
const riskValue = document.getElementById("risk-value");
const approvalBar = document.getElementById("approval-bar");
const riskBar = document.getElementById("risk-bar");
const actionText = document.getElementById("action-text");
const modelName = document.getElementById("model-name");
const driversList = document.getElementById("drivers-list");
const submitButton = document.getElementById("submit-button");
const tiltCards = document.querySelectorAll(".tilt-card");

function percentage(value) {
    return `${(value * 100).toFixed(1)}%`;
}

function updateBadge(category) {
    riskBadge.className = "badge";
    riskBadge.classList.add(category.toLowerCase());
    riskBadge.textContent = `${category} Risk`;
}

function renderDrivers(drivers) {
    driversList.innerHTML = "";
    drivers.forEach((driver) => {
        const li = document.createElement("li");
        li.textContent = `${driver.feature}: importance ${driver.importance}`;
        driversList.appendChild(li);
    });
}

function setLoadingState(isLoading) {
    submitButton.disabled = isLoading;
    submitButton.style.opacity = isLoading ? "0.75" : "1";
    submitButton.querySelector("span").textContent = isLoading ? "Analyzing Application..." : "Run Risk Assessment";
}

function attachTilt(card) {
    const maxTilt = 9;

    card.addEventListener("mousemove", (event) => {
        if (window.innerWidth < 900) {
            return;
        }

        const rect = card.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        const rotateY = ((x / rect.width) - 0.5) * (maxTilt * 2);
        const rotateX = ((y / rect.height) - 0.5) * -(maxTilt * 2);
        card.style.transform = `rotateX(${rotateX.toFixed(2)}deg) rotateY(${rotateY.toFixed(2)}deg) translateZ(0)`;
    });

    card.addEventListener("mouseleave", () => {
        card.style.transform = "";
    });
}

tiltCards.forEach(attachTilt);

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
            const firstError = Object.values(result.errors || {})[0] || result.message || "Prediction failed.";
            formMessage.textContent = firstError;
            setLoadingState(false);
            return;
        }

        const prediction = result.prediction;
        decisionTitle.textContent = `Approval probability: ${percentage(prediction.approval_probability)}`;
        approvalValue.textContent = percentage(prediction.approval_probability);
        riskValue.textContent = percentage(prediction.risk_probability);
        approvalBar.style.width = percentage(prediction.approval_probability);
        riskBar.style.width = percentage(prediction.risk_probability);
        actionText.textContent = prediction.recommended_action;
        modelName.textContent = prediction.model_name;
        updateBadge(prediction.risk_category);
        renderDrivers(prediction.top_risk_drivers || []);
    } catch (_error) {
        formMessage.textContent = "Unable to reach the prediction service.";
    } finally {
        setLoadingState(false);
    }
});
