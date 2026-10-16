const adminHealthBadge = document.getElementById("admin-health-badge");
const adminModel = document.getElementById("admin-model");
const adminRecentCount = document.getElementById("admin-recent-count");
const recentPredictions = document.getElementById("recent-predictions");

function renderRecentPredictions(items) {
    if (!items.length) {
        recentPredictions.innerHTML = `
            <article class="recent-card empty-card">
                <strong>No predictions yet</strong>
                <p>Recent assessed applications will appear here after users run checks from the main dashboard.</p>
            </article>
        `;
        return;
    }

    recentPredictions.innerHTML = items.map((item) => `
        <article class="recent-card">
            <div class="recent-card-head">
                <strong>Prediction #${item.id}</strong>
                <span>${item.checked_at}</span>
            </div>
            <p>Approval ${(item.prediction.approval_probability * 100).toFixed(1)}% | Risk ${item.prediction.risk_category}</p>
            <p>Action: ${item.prediction.recommended_action}</p>
            <p class="recent-payload">Inputs: ${JSON.stringify(item.inputs)}</p>
        </article>
    `).join("");
}

async function refreshAdminPanel() {
    try {
        const response = await fetch("/admin/data", { headers: { "Accept": "application/json" } });
        if (!response.ok) {
            return;
        }

        const data = await response.json();
        adminHealthBadge.textContent = data.health.status.toUpperCase();
        adminModel.textContent = data.health.model;
        adminRecentCount.textContent = data.health.recent_prediction_count;
        renderRecentPredictions(data.recent_predictions || []);
    } catch (_error) {
        // Keep the current admin state if refresh fails.
    }
}

refreshAdminPanel();
window.setInterval(refreshAdminPanel, 10000);
