from flask import Flask
from dotenv import load_dotenv
import logging
import threading
import os
from sqlalchemy import inspect

from apps.routes.anomaly import anomaly_bp
from apps.routes.summarization import summary_bp
from apps.services.classification_pipeline import set_interval, classification_flag_process, transcription_event_read
from apps.db.models import KeywordRule, AnomalyLog
from apps.db.tenant_manager import list_active_tenants, get_tenant_engine, tenant_session_scope
from logger.logging_config import setup_logging


load_dotenv()

# postgresql://postgres:123456@localhost:5432/postgres
# --- Read interval from env ---
INTERVAL_SECONDS = int(os.getenv("INTERVAL_SECONDS", "60"))


# --- Set config for classification pipeline ---
set_interval(INTERVAL_SECONDS)

# --- Create Flask App ---
app = Flask(__name__)
#--- Configure logging
setup_logging()

# --- Register Blueprints ---
app.register_blueprint(anomaly_bp, url_prefix="/anomaly")
app.register_blueprint(summary_bp, url_prefix="/summary")


def init_keyword_rules_table():
    """Ensure keyword/anomaly tables exist for each active tenant DB."""
    tenants = list_active_tenants()
    if not tenants:
        logging.warning("No active tenants found. Skipping keyword/anomaly table initialization.")
        return

    for tenant in tenants:
        try:
            tenant_engine = get_tenant_engine(tenant.id)
            inspector = inspect(tenant_engine)
            existing_tables = inspector.get_table_names(schema='winaudit')

            if 'keyword_rules' not in existing_tables:
                logging.info(f"[{tenant.slug}] Creating keyword_rules table...")
                KeywordRule.__table__.create(tenant_engine, checkfirst=True)

            if 'anomaly_log' not in existing_tables:
                logging.info(f"[{tenant.slug}] Creating anomaly_log table...")
                AnomalyLog.__table__.create(tenant_engine, checkfirst=True)

            with tenant_session_scope(tenant.id) as session:
                rule_count = session.query(KeywordRule).count()
                if rule_count == 0:
                    default_rules = [
                        KeywordRule(category='escalation_risk', keyword='supervisor', severity=2, action='flag', is_active=1),
                        KeywordRule(category='escalation_risk', keyword='manager', severity=2, action='flag', is_active=1),
                        KeywordRule(category='escalation_risk', keyword='complaint', severity=3, action='alert', is_active=1),
                        KeywordRule(category='customer_dissatisfaction', keyword='not happy', severity=2, action='flag', is_active=1),
                        KeywordRule(category='customer_dissatisfaction', keyword='frustrated', severity=2, action='flag', is_active=1),
                        KeywordRule(category='churn_risk', keyword='cancel', severity=2, action='flag', is_active=1),
                        KeywordRule(category='churn_risk', keyword='competitor', severity=2, action='flag', is_active=1),
                        KeywordRule(category='compliance_alert', keyword='refund', severity=1, action='flag', is_active=1),
                        KeywordRule(category='agent_issue', keyword='rude', severity=3, action='alert', is_active=1),
                    ]
                    session.add_all(default_rules)
                    session.commit()
                    logging.info(f"[{tenant.slug}] Seeded {len(default_rules)} keyword rules")
                else:
                    logging.info(f"[{tenant.slug}] keyword_rules already has {rule_count} rules")

        except Exception as e:
            logging.error(f"[{tenant.slug}] Failed to initialize keyword/anomaly tables: {e}")



# --- Run App and Background Threads ---
if __name__ == "__main__":
    logging.info("Starting classification pipeline...")
    
    # Initialize keyword rules table
    init_keyword_rules_table()

    # Start background threads
    classification_flag_thread = threading.Thread(target=classification_flag_process, daemon=True)
    transcription_event_thread = threading.Thread(target=transcription_event_read,  daemon=True)

    classification_flag_thread.start()
    transcription_event_thread.start()

    # Start Flask server
    try:
        # Disable debug and reloader to avoid double-loading the model (saves GPU memory)
        app.run(debug=False, use_reloader=False, host="0.0.0.0", port=5001)
    except KeyboardInterrupt:
        logging.info("Shutting down gracefully...")


