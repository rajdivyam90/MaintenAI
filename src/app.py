import os
import requests
import streamlit as st

st.set_page_config(
    page_title="MaintenAI — Predictive Maintenance",
    page_icon="🛠️",
    layout="wide",
)

# --- Optional Login Gate ---
# Set MAINTENAI_AUTH_ENABLED="true" in environment variables to require login.
AUTH_ENABLED = os.getenv("MAINTENAI_AUTH_ENABLED", "false").lower() == "true"
VALID_USERNAME = os.getenv("MAINTENAI_USER", "operator")
VALID_PASSWORD = os.getenv("MAINTENAI_PASS", "maintenai123")


def check_login() -> bool:
    if not AUTH_ENABLED:
        return True
    if st.session_state.get("authenticated", False):
        return True

    st.title("MaintenAI — Operator Login")
    st.caption("Sign in to submit machine telemetry and run AI maintenance diagnostics.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", type="primary")

    if submitted:
        if username == VALID_USERNAME and password == VALID_PASSWORD:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid username or password.")
    return False


if not check_login():
    st.stop()

# --- Main Operator Dashboard ---
st.title("MaintenAI — Predictive Maintenance Command Center")
st.caption("AI4I 2020 Telemetry → n8n Webhook → FastAPI ML Scoring → Gemini Diagnostics & Audit Log")

with st.sidebar:
    st.header("n8n Pipeline Settings")
    webhook_url = st.text_input(
        "Published n8n Webhook URL",
        value=os.getenv("N8N_WEBHOOK_URL", ""),
        placeholder="https://rajdivyam90.app.n8n.cloud/webhook/...",
        help="Paste the Production Webhook URL from your published n8n workflow.",
    )
    timeout_sec = st.slider("Request Timeout (seconds)", min_value=15, max_value=120, value=60)

    if AUTH_ENABLED:
        st.divider()
        if st.button("Log Out", use_container_width=True):
            st.session_state["authenticated"] = False
            st.rerun()

col_left, col_right = st.columns([1, 1.35], gap="large")

with col_left:
    st.subheader("Machine Sensor Telemetry")
    with st.form("telemetry_form"):
        machine_id = st.text_input("Machine ID", value="MCH-102")
        machine_type = st.selectbox("Machine Type", options=["L", "M", "H"], index=0)
        air_temp = st.number_input("Air Temperature [K]", value=300.1, step=0.1, format="%.1f")
        process_temp = st.number_input("Process Temperature [K]", value=308.6, step=0.1, format="%.1f")
        rpm = st.number_input("Rotational Speed [rpm]", value=1350, step=10)
        torque = st.number_input("Torque [Nm]", value=62.5, step=0.5, format="%.1f")
        tool_wear = st.number_input("Tool Wear [min]", value=210, step=5)
        run_clicked = st.form_submit_button("Run Diagnosis via n8n", type="primary", use_container_width=True)

with col_right:
    st.subheader("Pipeline Output & AI Diagnosis")
    if run_clicked:
        if not webhook_url.strip():
            st.error("Please enter your published n8n Webhook URL in the sidebar.")
        else:
            payload = {
                "machine_id": machine_id.strip(),
                "machine_type": machine_type,
                "type": machine_type,
                "air_temperature_k": float(air_temp),
                "process_temperature_k": float(process_temp),
                "rotational_speed_rpm": int(rpm),
                "torque_nm": float(torque),
                "tool_wear_min": int(tool_wear),
            }
            try:
                with st.spinner("Sending telemetry to n8n (FastAPI scoring + Gemini agent + logging)..."):
                    resp = requests.post(webhook_url.strip(), json=payload, timeout=timeout_sec)
                    resp.raise_for_status()
                    data = resp.json()

                st.success("Workflow completed and returned response.")

                # Extract diagnosis cleanly whether wrapped or top-level
                diagnosis = data.get("diagnosis", data) if isinstance(data, dict) else data
                scoring = data.get("scoring") if isinstance(data, dict) else None

                if isinstance(scoring, dict):
                    prob = scoring.get("failure_probability")
                    risk = scoring.get("risk_level")
                    anomaly = scoring.get("anomaly_flag")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Failure Probability", f"{float(prob):.1%}" if prob is not None else "N/A")
                    m2.metric("Risk Level", str(risk) if risk is not None else "N/A")
                    m3.metric("Anomaly Flag", str(anomaly) if anomaly is not None else "N/A")

                if isinstance(diagnosis, dict):
                    if diagnosis.get("escalation_required"):
                        st.warning("Escalation Required — Alert & audit log triggered.")
                    if diagnosis.get("summary") or diagnosis.get("root_cause"):
                        st.markdown("**Diagnostic Summary**")
                        st.write(diagnosis.get("summary") or diagnosis.get("root_cause"))
                    if diagnosis.get("recommended_actions"):
                        st.markdown("**Recommended Actions**")
                        actions = diagnosis["recommended_actions"]
                        if isinstance(actions, list):
                            for item in actions:
                                st.markdown(f"* {item}")
                        else:
                            st.write(actions)

                with st.expander("Full Response JSON", expanded=not isinstance(diagnosis, dict)):
                    st.json(data)

            except requests.exceptions.Timeout:
                st.error(f"Request timed out after {timeout_sec}s. Try increasing the timeout in the sidebar.")
            except requests.exceptions.RequestException as exc:
                st.error(f"Webhook request failed: {exc}")
            except ValueError:
                st.warning("Received a non-JSON response from webhook:")
                st.text(resp.text)