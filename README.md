# MaintenAI — AI-Powered Predictive Maintenance Agent



### Portfolio \& Industrial AI Project



#### Live Demo

##### Streamlit Dashboard: https://maintenai-ui-455685389892.asia-south2.run.app



Note: Hosted on Google Cloud Run (asia-south2). If the service has scaled down after an idle period, the first request may take 5–10 seconds to wake up.



#### Business Objective:



Build an end-to-end AI-powered predictive maintenance system that ingests industrial machine telemetry, predicts failure risk and anomalies using Machine Learning, diagnoses root causes with an LLM agent, enforces deterministic safety escalation rules, and generates structured maintenance reports.



#### Problem Statement:



Industrial manufacturing operations rely heavily on reactive repairs, fixed-interval preventive schedules, or periodic manual inspections. Unexpected equipment breakdowns cause costly unplanned downtime, while raw sensor alerts without diagnostic context force maintenance engineers to manually correlate telemetry readings, check failure thresholds, and prioritize critical interventions.



#### Solution:



MaintenAI combines supervised Machine Learning, Generative AI reasoning, and workflow orchestration into a microservice architecture. Rather than acting as a standalone chatbot or raw classifier, it executes a deterministic, auditable sequence—combining quantitative failure scoring (FastAPI + Scikit-Learn/XGBoost) with root-cause fault diagnosis (Gemini LLM) and automated alerting (n8n).



#### Agent Workflow:



1. Telemetry Intake: Receive machine identifier, machine quality tier (L, M, H), and sensor readings.

2\. Validation \& Feature Engineering: Validate inputs and compute domain features (temperature differential Delta and mechanical power).

3\. ML Failure Scoring \& Anomaly Detection: Estimate failure probability, binary failure prediction, anomaly flag, and top contributing features.

4\. AI Root-Cause Diagnosis: Interpret ML outputs alongside AI4I 2020 physical failure thresholds (OSF, HDF, TWF, PWF, RNF).

5\. Priority \& Confidence Assignment: Classify maintenance urgency ('Normal', 'Medium', 'High', 'Critical') and evaluate diagnostic confidence.

6\. Safety \& Escalation Guard: Trigger mandatory escalation when critical failure thresholds or multiple fault modes are exceeded.

7\. Audit Logging \& Alerting: Persist incident diagnostics and notify maintenance engineers for critical escalations.

8\. Structured Report Generation: Return a standardized JSON response and human-readable maintenance report to the UI.



#### System Architecture



Machine Sensor Telemetry / Streamlit UI (Cloud Run: maintenai-ui)

&#x20;                       ↓

&#x20;             n8n Cloud Webhook

&#x20;                       ↓

&#x20;       Input Validation \& Normalization

&#x20;                       ↓

&#x20; FastAPI ML Scoring Engine (Cloud Run: maintenai-api)

&#x20;                       ↓

&#x20;      Gemini AI Maintenance Diagnosis Agent

&#x20;                       ↓

&#x20;         Structured JSON Validation

&#x20;                       ↓

&#x20;         Safety \& Escalation Guard

&#x20;            ↙                 ↘

&#x20;  Critical Escalation     Standard Advisory

&#x20;            ↘                 ↙

&#x20;         Audit \& Incident Logging

&#x20;                       ↓

&#x20;       Final Maintenance Report (JSON)



#### Failure Modes \& Priority Policy



* Critical (escalation\_required: true): Failure probability >= 0.80 or multiple physical fault thresholds exceeded simultaneously—such as Overstrain Failure (OSF) (Torque × Tool Wear > 11,000 Nm·min for Type L) or Heat Dissipation Failure (HDF) (Delta T < 8.6 K while RPM < 1380.
* High: Single fault threshold approached or breached (e.g., Tool Wear Failure (TWF) between 200–240 min) requiring scheduled priority intervention.
* Medium: Minor parameter drift or early anomaly signal requiring preventive inspection.
* Normal (No Failure): Telemetry within nominal operating envelopes (Delta T approx 10 K, Torque 30–48 Nm, RPM 1450–1750, Tool Wear < 150 min).



#### Safety \& Operational Guardrails



* Deterministic Escalation Guard: High-probability predictions and multi-fault threshold breaches automatically set escalation\_required: true so critical equipment risks cannot be silently downgraded.
* Zero Hardcoded Secrets: Webhook URLs, API credentials, and model endpoints are injected via Cloud Run environment variables and excluded from version control.
* Human-in-the-Loop Actionability: The agent recommends safe shutdown, inspection, and component replacement procedures while leaving physical equipment lockout and intervention to authorized maintenance engineers.



#### Sample Test Cases (For Live Demo)



Use these two telemetry profiles in the live Streamlit UI to test both healthy and critical fault scenarios:



Parameter



&#x20;                                 Healthy Baseline (MCH-101)                                            Critical Multi-Fault (MCH-102)

Machine Type                                     M                                                                     L

Air Temperature \[K]                            300.0                                                                 300.1

Process Temperature \[K]                        310.0                                                                 308.6

Rotational Speed \[rpm]                         1550                                                                  1350

Torque \[Nm]                                    40.0                                                                  62.5

Tool Wear \[min]                                45                                                                    210

Expected                          ResultNormal / No Escalation                                     Critical — OSF + HDF + TWF Escalation



#### Technology Stack



* Machine Learning \& Data Science: Python, Pandas, NumPy, Scikit-Learn, XGBoost (trained on the AI4I 2020 Predictive Maintenance Dataset)
* Inference Backend: FastAPI, Uvicorn, Pydantic (maintenai-api on Google Cloud Run)
* Generative AI: Google Gemini LLM with structured JSON schema enforcement
* Workflow Orchestration: n8n Cloud (Webhooks, HTTP nodes, conditional routing, audit logging)
* Frontend Command Center: Streamlit (maintenai-ui on Google Cloud Run)
* Cloud \& DevOps: Docker (multi-service Dockerfile.api \& Dockerfile.ui), Google Cloud Run (asia-south2), GitHub.

#### 

#### Run Locally



1\. Start the FastAPI ML Scoring Service



pip install -r requirements.txt

uvicorn app.main:app --host 0.0.0.0 --port 8000



2\. Start the Streamlit Command Center



pip install -r src/requirements.txt

export N8N\_WEBHOOK\_URL="your\_n8n\_webhook\_url"

streamlit run src/app.py

#### 

#### n8n \& Cloud Run Setup



* Import the workflow JSON into n8n Cloud and activate the production webhook trigger.
* Configure the HTTP Request node to point to your deployed maintenai-api /predict endpoint.
* Add your Google Gemini API credential to the AI Diagnosis node and enforce structured JSON output.
* Deploy maintenai-api and maintenai-ui to Google Cloud Run using their respective Dockerfiles (Dockerfile.api and src/Dockerfile.ui), passing N8N\_WEBHOOK\_URL as an environment variable.

