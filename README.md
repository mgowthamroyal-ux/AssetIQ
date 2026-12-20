# AI-Powered Enterprise Asset Management System (AgentAI-040)
## Setup
```
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # add OPENAI_API_KEY (optional: without it, GenAI falls back to templates)
python generate_data.py  # 500 assets, 5000 work orders, 343 sensor assets, 230 failures, parts, suppliers, depreciation
python pipeline.py       # reliability, hierarchy, XGBoost models, anomalies, criticality, scheduler, spares, TCO, GenAI docs
streamlit run app.py
```
Folders: data/ models/ output/ reports/ logs/ (audit_log.csv, genai_log.csv). Asset DB = CSV + networkx hierarchy (SQLAlchemy/SQLite optional).
## Asset taxonomy
Types: Pump, Motor, Compressor, Generator, HVAC, Server, Vehicle. Criticality: Low/Medium/High/Critical. Hierarchy: Compressor/Generator/HVAC -> Pump -> Motor (networkx).
## Criticality matrix
impact = weighted(safety 0.5, production 0.3, cost 0.2), 0-100; likelihood = 50% model failure probability + 50% normalised historical downtime; risk = impact*likelihood/100. Bands: Critical >=80, High 60-79, Medium 40-59, Low <40. Weights editable in Admin.
## RUL methodology
Features: rolling 7d mean/std, 7d-vs-30d trend, 7d diff for temperature/vibration/pressure/current/oil, age, days since maintenance, preventive compliance, failures in last 365d, criticality, spare availability, technician, ambient. Label = failure within 30 days. Chronological 70/15/15 split, scale_pos_weight, Optuna tuning. RUL regressor (XGBoost) trained on rows within 45 days of a failure; healthy assets use remaining design life. SHAP: global + per-asset top-5.
Anomalies: per-asset IsolationForest(contamination=0.03, n_estimators=200) + z-score (|z|>=3), alert needs 2 consecutive hits. Precision = share of alerts within 45 days before a failure.
Synthetic impact estimates (documented assumptions): downtime reduction = recall x 0.75, life extension = recall x 0.30, maintenance cost reduction = recall x 0.25.
## Data schema
assets, asset_hierarchy, maintenance_history, sensor_data, failure_events, work_orders, spare_parts, suppliers, depreciation (see data/*.csv headers). 20% of failures are sudden (no sensor drift) so metrics are realistic, not perfect.
## Roles
Operator (own assets), Maintenance Engineer (assigned), Plant Manager (all + analytics), CFO (financial), Admin (config, retrain, what-if, logs).
