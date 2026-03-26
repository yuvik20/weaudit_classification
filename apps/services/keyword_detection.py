"""
Configurable Keyword Detection Engine for Call Quality Analysis.

This module provides:
- Database-backed keyword rules management
- Pattern matching for various anomaly categories
- PII detection (phone numbers, emails, Aadhaar, etc.)
- Configurable severity levels and actions
"""
import re
import json
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from apps.db.models import KeywordRule, AnomalyLog
from apps.db.tenant_manager import tenant_session_scope


logger = logging.getLogger(__name__)

# Default keyword rules (used if database is empty)
DEFAULT_KEYWORD_RULES = {
    'escalation_risk': [
        ('file a complaint', 3, 'alert'),
        ('file complaint', 3, 'alert'),
        ('lodge complaint', 3, 'alert'),
        ('register complaint', 3, 'alert'),
        ('supervisor', 2, 'flag'),
        ('manager', 2, 'flag'),
        ('escalate', 2, 'flag'),
        ('higher authority', 3, 'alert'),
        ('legal action', 3, 'alert'),
        ('lawyer', 3, 'alert'),
        ('court', 3, 'alert'),
        ('sue you', 3, 'alert'),
        ('consumer forum', 3, 'alert'),
        ('ombudsman', 3, 'alert'),
        ('regulatory', 2, 'flag'),
        ('rbi complaint', 3, 'alert'),
        ('sebi', 2, 'flag'),
    ],
    'customer_dissatisfaction': [
        ('not happy', 2, 'flag'),
        ('unhappy', 2, 'flag'),
        ('frustrated', 2, 'flag'),
        ('disappointed', 2, 'flag'),
        ('terrible', 2, 'flag'),
        ('worst service', 3, 'alert'),
        ('pathetic', 2, 'flag'),
        ('useless', 2, 'flag'),
        ('horrible', 2, 'flag'),
        ('disgusted', 2, 'flag'),
        ('fed up', 2, 'flag'),
        ('annoyed', 1, 'flag'),
        ('angry', 2, 'flag'),
        ('furious', 3, 'alert'),
    ],
    'churn_risk': [
        ('cancel', 2, 'flag'),
        ('cancellation', 2, 'flag'),
        ('close account', 3, 'alert'),
        ('terminate', 2, 'flag'),
        ('discontinue', 2, 'flag'),
        ('switch to', 2, 'flag'),
        ('moving to', 2, 'flag'),
        ('competitor', 2, 'flag'),
        ('better offer', 2, 'flag'),
        ('port out', 3, 'alert'),
        ('porting', 2, 'flag'),
        ('close my', 2, 'flag'),
    ],
    'compliance_alert': [
        ('not informed', 2, 'flag'),
        ('didnt tell', 2, 'flag'),
        ('hidden charges', 3, 'alert'),
        ('misleading', 2, 'flag'),
        ('fraud', 3, 'alert'),
        ('cheating', 3, 'alert'),
        ('scam', 3, 'alert'),
        ('misrepresentation', 2, 'flag'),
        ('without consent', 3, 'alert'),
        ('unauthorized', 2, 'flag'),
    ],
}

# PII Pattern Detection
PII_PATTERNS = {
    'phone_number': [
        r'\b\d{10}\b',  # 10-digit phone
        r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # XXX-XXX-XXXX
        r'\+91[-.\s]?\d{10}\b',  # India +91
    ],
    'email': [
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    ],
    'aadhaar': [
        r'\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b',  # XXXX XXXX XXXX
    ],
    'pan_card': [
        r'\b[A-Z]{5}\d{4}[A-Z]\b',  # XXXXX9999X
    ],
    'credit_card': [
        r'\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b',  # XXXX XXXX XXXX XXXX
    ],
    'bank_account': [
        r'\b\d{9,18}\b',  # 9-18 digit account numbers
    ],
}


class KeywordDetectionEngine:
    """Configurable keyword detection engine with database-backed rules."""

    def __init__(self, tenant_id: int):
        self.tenant_id = tenant_id
        self.keyword_rules: Dict[str, List[Tuple[str, int, str]]] = {}
        self.compiled_patterns: Dict[str, List[re.Pattern]] = {}
        self._load_rules()
        self._compile_pii_patterns()

    def _load_rules(self) -> None:
        """Load keyword rules from tenant DB or use defaults."""
        try:
            with tenant_session_scope(self.tenant_id) as session:
                db_rules = session.query(KeywordRule).filter(KeywordRule.is_active == 1).all()

            if db_rules:
                for rule in db_rules:
                    if rule.category not in self.keyword_rules:
                        self.keyword_rules[rule.category] = []
                    self.keyword_rules[rule.category].append(
                        (rule.keyword.lower(), rule.severity, rule.action or 'flag')
                    )
                logger.info(f"[KeywordEngine] Loaded {len(db_rules)} rules from tenant_id={self.tenant_id}")
            else:
                self.keyword_rules = {
                    cat: [(kw, sev, act) for kw, sev, act in rules]
                    for cat, rules in DEFAULT_KEYWORD_RULES.items()
                }
                logger.info(f"[KeywordEngine] Using default keyword rules for tenant_id={self.tenant_id}")

        except Exception as e:
            logger.warning(f"[KeywordEngine] Failed to load from DB for tenant_id={self.tenant_id}, using defaults: {e}")
            self.keyword_rules = {
                cat: [(kw, sev, act) for kw, sev, act in rules]
                for cat, rules in DEFAULT_KEYWORD_RULES.items()
            }

    def _compile_pii_patterns(self) -> None:
        for pii_type, patterns in PII_PATTERNS.items():
            self.compiled_patterns[pii_type] = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]

    def reload_rules(self) -> None:
        self.keyword_rules = {}
        self._load_rules()

    def detect_keywords(self, text: str) -> Tuple[bool, List[Dict]]:
        text_lower = text.lower()
        detected_issues = []
        total_severity = 0

        for category, rules in self.keyword_rules.items():
            for keyword, severity, action in rules:
                if keyword in text_lower:
                    detected_issues.append({
                        'category': category,
                        'keyword': keyword,
                        'severity': severity,
                        'action': action,
                        'type': 'keyword'
                    })
                    total_severity += severity
                    break

        is_anomaly = total_severity >= 4 or any(i['severity'] >= 3 for i in detected_issues)
        return is_anomaly, detected_issues

    def detect_pii(self, text: str) -> Tuple[bool, List[Dict]]:
        detected_pii = []
        for pii_type, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                matches = pattern.findall(text)
                if matches:
                    detected_pii.append({
                        'type': 'pii',
                        'pii_type': pii_type,
                        'count': len(matches),
                        'category': 'compliance_alert',
                        'severity': 2 if pii_type in ['email', 'phone_number'] else 3,
                        'action': 'flag'
                    })
                    break

        return len(detected_pii) > 0, detected_pii

    def analyze_text(self, text: str) -> Dict:
        keyword_anomaly, keyword_issues = self.detect_keywords(text)
        has_pii, pii_issues = self.detect_pii(text)
        all_issues = keyword_issues + pii_issues
        total_severity = sum(i['severity'] for i in all_issues)
        is_anomaly = keyword_anomaly or (has_pii and total_severity >= 4)

        return {
            'is_anomaly': is_anomaly,
            'total_severity': total_severity,
            'keyword_issues': keyword_issues,
            'pii_issues': pii_issues,
            'all_issues': all_issues,
            'has_pii': has_pii,
            'categories_detected': list(set(i['category'] for i in all_issues)),
            'high_severity_count': sum(1 for i in all_issues if i['severity'] >= 3),
            'recommended_action': 'alert' if total_severity >= 6 else 'flag' if total_severity >= 3 else 'none'
        }

    def log_anomaly(self, transcription_id: int, anomaly_type: str, details: Dict) -> Optional[int]:
        try:
            with tenant_session_scope(self.tenant_id) as session:
                anomaly = AnomalyLog(
                    transcription_id=transcription_id,
                    anomaly_type=anomaly_type,
                    anomaly_details=json.dumps(details),
                    severity_score=details.get('total_severity', 0),
                    resolved=0
                )
                session.add(anomaly)
                session.commit()
                return anomaly.anomaly_id
        except Exception as e:
            logger.error(f"[KeywordEngine] Failed to log anomaly: {e}")
            return None



# Global engine instances by tenant
_keyword_engine_cache: Dict[int, KeywordDetectionEngine] = {}


def get_keyword_engine(tenant_id: int) -> KeywordDetectionEngine:
    """Get or create the keyword detection engine singleton per tenant."""
    if tenant_id not in _keyword_engine_cache:
        _keyword_engine_cache[tenant_id] = KeywordDetectionEngine(tenant_id=tenant_id)
    return _keyword_engine_cache[tenant_id]


def detect_anomalies(text: str, tenant_id: int = None) -> Dict:
    """Convenience function for anomaly detection."""
    if tenant_id is None:
        logger.warning("[KeywordEngine] tenant_id missing; returning safe default")
        return {
            'is_anomaly': False,
            'total_severity': 0,
            'keyword_issues': [],
            'pii_issues': [],
            'all_issues': [],
            'has_pii': False,
            'categories_detected': [],
            'high_severity_count': 0,
            'recommended_action': 'none'
        }

    engine = get_keyword_engine(tenant_id)
    return engine.analyze_text(text)


def seed_default_rules(tenant_id: int) -> int:
    """Seed tenant DB with default keyword rules if empty."""
    count = 0
    try:
        with tenant_session_scope(tenant_id) as session:
            existing = session.query(KeywordRule).count()
            if existing > 0:
                logger.info(f"[KeywordEngine] tenant_id={tenant_id} already has {existing} rules")
                return 0

            for category, rules in DEFAULT_KEYWORD_RULES.items():
                for keyword, severity, action in rules:
                    session.add(KeywordRule(
                        category=category,
                        keyword=keyword,
                        severity=severity,
                        action=action,
                        is_active=1,
                        created_by='system'
                    ))
                    count += 1

            session.commit()
            logger.info(f"[KeywordEngine] Seeded {count} default keyword rules for tenant_id={tenant_id}")
    except Exception as e:
        logger.error(f"[KeywordEngine] Failed to seed rules for tenant_id={tenant_id}: {e}")

    return count


