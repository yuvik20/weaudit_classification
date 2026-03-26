import threading
import time
import logging
import re
import os
from collections import deque
from typing import Dict, List, Tuple

from apps.db.models import ClassificationFlags, Transcription, TranscriptionEvents, CallMetrics
from datetime import datetime
from apps.services.classification_type_openai import run_classification_pipeline
from apps.services.sentiment_type_openai import get_sentiment
from constants import CLASSIFICATION_ID, TRANSCRIPTION_ID
from apps.db.tenant_manager import list_active_tenants, tenant_session_scope
 

# Globals
data_queue = deque()
lock = threading.Lock()
INTERVAL_SECONDS = 60

logger = logging.getLogger(__name__)

# Anomaly detection keywords - escalation risks
ANOMALY_KEYWORDS = {
    'escalation_risk': [
        'file a complaint', 'file complaint', 'lodge complaint', 'register complaint',
        'supervisor', 'manager', 'escalate', 'higher authority',
        'legal action', 'lawyer', 'court', 'sue you', 'consumer forum',
        'ombudsman', 'regulatory', 'rbi complaint', 'sebi'
    ],
    'customer_dissatisfaction': [
        'not happy', 'unhappy', 'frustrated', 'disappointed', 'terrible',
        'worst service', 'pathetic', 'useless', 'horrible', 'disgusted',
        'fed up', 'annoyed', 'angry', 'furious'
    ],
    'churn_risk': [
        'cancel', 'cancellation', 'close account', 'terminate', 'discontinue',
        'switch to', 'moving to', 'competitor', 'better offer',
        'port out', 'porting', 'close my'
    ],
    'compliance_alert': [
        'not informed', 'didnt tell', 'hidden charges', 'misleading',
        'fraud', 'cheating', 'scam', 'misrepresentation'
    ]
}

# Mandatory compliance elements (classification IDs)
MANDATORY_COMPLIANCE_FLAGS = {
    1: 'Greetings',      # Must have greeting
    2: 'Disclaimer',     # Must have disclaimer for regulated calls
    3: 'Closing'         # Must have proper closing
}


def set_interval(interval):
    global INTERVAL_SECONDS
    INTERVAL_SECONDS = interval


def detect_keyword_anomalies(text: str, tenant_id: int = None) -> Tuple[bool, List[str]]:

    """
    Detect anomalies based on keywords in the transcript.
    Uses the configurable keyword detection engine.
    Returns: (is_anomaly, list of detected anomaly types)
    """
    try:
        from apps.services.keyword_detection import detect_anomalies
        
                # Use the keyword detection engine
        result = detect_anomalies(text, tenant_id=tenant_id)



        
        # Format detected issues as strings
        detected_anomalies = [
            f"{issue['category']}:{issue.get('keyword', issue.get('pii_type', 'unknown'))}"
            for issue in result.get('all_issues', [])
        ]
        
        return result.get('is_anomaly', False), detected_anomalies
        
    except Exception as e:
        logger.warning(f"[KeywordDetection] Engine error, falling back to basic detection: {e}")
        
        # Fallback to basic detection
        text_lower = text.lower()
        detected_anomalies = []
        
        for anomaly_type, keywords in ANOMALY_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text_lower:
                    detected_anomalies.append(f"{anomaly_type}:{keyword}")
                    break
        
        return len(detected_anomalies) > 0, detected_anomalies


def detect_compliance_anomalies(flags_dict: Dict[str, bool], classification_ids: List[int]) -> Tuple[bool, List[str]]:
    """
    Detect compliance anomalies based on missing mandatory elements.
    Returns: (is_anomaly, list of missing compliance elements)
    """
    missing_elements = []
    
    # Check for missing greetings (ID 1)
    if 1 not in classification_ids:
        missing_elements.append("missing_greeting")
    
    # Check for missing closing (ID 3)
    if 3 not in classification_ids:
        missing_elements.append("missing_closing")
    
    # If personal info was shared, disclaimer should be present (ID 2)
    if flags_dict.get('is_personal_info_present', False) and 2 not in classification_ids:
        missing_elements.append("missing_disclaimer_with_pii")
    
    # Agent professionalism and clarity are important
    if not flags_dict.get('is_agent_professionalism_present', True):
        missing_elements.append("lack_of_professionalism")
    
    if not flags_dict.get('is_agent_clarity_present', True):
        missing_elements.append("lack_of_clarity")
    
    return len(missing_elements) > 0, missing_elements


def detect_model_anomaly(text: str) -> Tuple[bool, str]:
    """
    Use ML model for anomaly detection if available.
    Returns: (is_anomaly, prediction_result)
    """
    try:
        model_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'model')
        model_path = os.path.join(model_dir, 'naive_bayes_model.pkl')
        
        if os.path.exists(model_path):
            from apps.services.anomaly_detector import predict_anomaly
            result = predict_anomaly(text, model_dir)
            return result == "Anomaly", result
        else:
            logger.debug("ML anomaly model not found, skipping model-based detection")
            return False, "Model not available"
    except Exception as e:
        logger.warning(f"Error in model-based anomaly detection: {e}")
        return False, f"Error: {str(e)}"


def comprehensive_anomaly_detection(
    text: str,
    flags_dict: Dict[str, bool],
    classification_ids: List[int],
    tenant_id: int = None
) -> Tuple[bool, Dict]:

    """
    Comprehensive anomaly detection combining multiple methods.
    Returns: (is_anomaly, detection_details)
    """
    detection_details = {
        'keyword_anomalies': [],
        'compliance_anomalies': [],
        'model_prediction': None,
        'overall_score': 0,
        'is_anomaly': False,
        'anomaly_reasons': []
    }
    
        # 1. Keyword-based anomaly detection
    keyword_anomaly, keyword_details = detect_keyword_anomalies(text, tenant_id=tenant_id)
    detection_details['keyword_anomalies'] = keyword_details

    if keyword_anomaly:
        detection_details['overall_score'] += 30
        detection_details['anomaly_reasons'].extend(keyword_details)
    
    # 2. Compliance anomaly detection
    compliance_anomaly, compliance_details = detect_compliance_anomalies(flags_dict, classification_ids)
    detection_details['compliance_anomalies'] = compliance_details
    if compliance_anomaly:
        detection_details['overall_score'] += 20
        detection_details['anomaly_reasons'].extend(compliance_details)
    
    # 3. Model-based anomaly detection (if available)
    model_anomaly, model_result = detect_model_anomaly(text)
    detection_details['model_prediction'] = model_result
    if model_anomaly:
        detection_details['overall_score'] += 25
        detection_details['anomaly_reasons'].append(f"model:{model_result}")
    
    # 4. Determine overall anomaly status
    # Anomaly threshold: score >= 25 means flagged as anomaly
    detection_details['is_anomaly'] = detection_details['overall_score'] >= 25
    
    return detection_details['is_anomaly'], detection_details


def transcription_event():
    """Load pending transcriptions from all active tenant DBs into the queue."""
    tenants = list_active_tenants()
    if not tenants:
        logger.warning("[Producer] No active tenants found in control DB")
        return

    for tenant in tenants:
        tenant_id = tenant.id
        try:
            with tenant_session_scope(tenant_id) as session:
                results = (
                    session.query(TranscriptionEvents.transcription_id, Transcription.audio, Transcription.analysis_type)
                    .join(Transcription, TranscriptionEvents.transcription_id == Transcription.transcription_id)
                    .filter(TranscriptionEvents.classification_status == 0)
                    .all()
                )

                for transcription_id, transcript, analysis_type in results:
                    try:
                        time.sleep(0.1)
                        with lock:
                            data_queue.append((tenant_id, transcription_id, transcript, analysis_type or 'call'))
                            logger.info(
                                f"[Producer] Enqueued tenant_id={tenant_id}, transcription_id={transcription_id}, "
                                f"analysis_type={analysis_type or 'call'}, transcript_length={len(transcript)} chars"
                            )
                    except Exception as queue_error:
                        logger.error(f"[Producer Queue Error] tenant_id={tenant_id}: {queue_error}")
        except Exception as e:
            logger.error(f"Error reading transcription events for tenant_id={tenant_id}: {e}")



def classification_flag_process():
    """Process queue items and persist classification per tenant DB."""
    while True:
        item = None
        with lock:
            if data_queue:
                item = data_queue.popleft()

        if not item:
            time.sleep(0.5)
            continue

        tenant_id, transcription_id, audio_text, analysis_type = item
        logger.info(
            f"[classification] Processing tenant_id={tenant_id}, transcription_id={transcription_id}, "
            f"analysis_type={analysis_type}"
        )

        try:
            flags_dict, classification_ids = run_classification_pipeline(audio_text, analysis_type=analysis_type)
            logger.info(f"[classification] Flags dict: {flags_dict}")
            logger.info(f"[classification] Classification IDs: {classification_ids}")

            is_anomaly, anomaly_details = comprehensive_anomaly_detection(
                audio_text,
                flags_dict,
                classification_ids,
                tenant_id=tenant_id
            )

            if is_anomaly:
                logger.info(
                    f"[classification] ANOMALY DETECTED tenant_id={tenant_id}, transcription_id={transcription_id}: "
                    f"Score={anomaly_details['overall_score']}, Reasons={anomaly_details['anomaly_reasons']}",
                    extra={TRANSCRIPTION_ID: transcription_id}
                )
            else:
                logger.info(
                    f"[classification] Normal interaction tenant_id={tenant_id}, transcription_id={transcription_id}: "
                    f"Score={anomaly_details['overall_score']}",
                    extra={TRANSCRIPTION_ID: transcription_id}
                )

            sentiment_score, sentiment_label = get_sentiment(audio_text, analysis_type=analysis_type)
            logger.info(
                f"[classification] Sentiment tenant_id={tenant_id}, transcription_id={transcription_id}: "
                f"score={sentiment_score}, label={sentiment_label}",
                extra={TRANSCRIPTION_ID: transcription_id}
            )

            with tenant_session_scope(tenant_id) as session:
                try:
                    deleted = session.query(ClassificationFlags).filter_by(
                        transcription_id=transcription_id
                    ).delete(synchronize_session=False)

                    if deleted > 0:
                        logger.info(
                            f"[classification] Deleted {deleted} existing flags for transcription_id={transcription_id}"
                        )

                    now = datetime.utcnow()
                    rows = [
                        ClassificationFlags(
                            transcription_id=transcription_id,
                            classification_id=cid,
                            created_by='pipeline',
                            created_at=now,
                            updated_at=now
                        )
                        for cid in classification_ids
                    ]

                    if rows:
                        session.add_all(rows)

                    event = session.query(TranscriptionEvents).filter_by(
                        transcription_id=transcription_id
                    ).first()

                    if event:
                        event.classification_status = 1

                    # Upsert call_metrics: update sentiment if row exists, else create row
                    metrics_row = session.query(CallMetrics).filter_by(transcription_id=transcription_id).first()
                    if metrics_row:
                        metrics_row.sentiment_score = sentiment_score
                        metrics_row.sentiment_label = sentiment_label
                    else:
                        metrics_row = CallMetrics(
                            transcription_id=transcription_id,
                            sentiment_score=sentiment_score,
                            sentiment_label=sentiment_label or "neutral",
                        )
                        session.add(metrics_row)

                    session.commit()
                    logger.info(
                        f"[classification] Successfully processed tenant_id={tenant_id}, "
                        f"transcription_id={transcription_id}: {len(classification_ids)} flags saved, is_anomaly={is_anomaly}",
                        extra={TRANSCRIPTION_ID: transcription_id}
                    )
                except Exception as db_error:
                    logger.error(f"[DB Insert Error] tenant_id={tenant_id}, transcription_id={transcription_id}: {db_error}")
                    session.rollback()
                    event = session.query(TranscriptionEvents).filter_by(
                        transcription_id=transcription_id
                    ).first()
                    if event:
                        event.classification_status = -1
                        session.commit()

        except Exception as e:
            logger.error(
                f"[Consumer Error] tenant_id={tenant_id}, transcription_id={transcription_id}: {e}",
                exc_info=True
            )
            try:
                with tenant_session_scope(tenant_id) as session:
                    event = session.query(TranscriptionEvents).filter_by(
                        transcription_id=transcription_id
                    ).first()
                    if event:
                        event.classification_status = -1
                        session.commit()
            except Exception:
                logger.exception(
                    f"[Consumer Error] Failed to mark classification_status=-1 for tenant_id={tenant_id}, "
                    f"transcription_id={transcription_id}"
                )

        time.sleep(0.2)



def transcription_event_read():
    """Runs the producer function every INTERVAL_SECONDS."""
    while True:
        logger.debug("[Scheduler] Running transcription_event...")
        transcription_event()
        logger.debug(f"[Scheduler] Sleeping for {INTERVAL_SECONDS} seconds...")
        time.sleep(INTERVAL_SECONDS)
