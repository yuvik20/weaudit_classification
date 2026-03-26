# models.py
# Note this is a readonly class and not changes should be made in this class. This class is copy of models.py class from transcription service.
# If you need to make any changes int this class, first do that in transcriotion service and then copy that class over here.
#Note: We should look for automatic generation of this class at some point.
# models.py
from datetime import datetime
from apps.db.base import Base
from sqlalchemy import Column, ForeignKey, Integer, String, DateTime, Text, func

class Transcription(Base):
    __tablename__ = "transcription"
    __table_args__ = {"schema": "winaudit"}
    
    transcription_id = Column(Integer, primary_key=True)
    analysis_type = Column(String(20), nullable=False, default='call')
    audio = Column(Text, nullable=False)
    diarization = Column(Text, nullable=True)  # New column for diarization
    audio_file_name = Column(String(200), nullable=False)
    agent_name = Column(String(100), nullable=True)
    call_duration_sec = Column(Integer, nullable=True)  
    call_start_time = Column(DateTime, nullable=True)  
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    created_by = Column(String(100), nullable=True)
    
    def __repr__(self):
        return f'<transcription{self.transcription_id}>'

class TranscriptionEvents(Base):
    __tablename__ = "transcription_events"
    __table_args__ = {"schema": "winaudit"}
    
    transcription_id = Column(Integer, ForeignKey('winaudit.transcription.transcription_id'), nullable=False, primary_key=True)
    classification_status = Column(Integer, nullable=False, default=0)  # 0: Not Classified, 1: Classified
    
    def __repr__(self):
        return f'<transcription_event {self.transcription_id})>'
    
class Classification(Base):
    __tablename__ = "classification"
    __table_args__ = {"schema": "winaudit"}
    
    classification_id = Column(Integer, primary_key=True)
    classification_description = Column(String(200), nullable=False)
    classification_score = Column(Integer, nullable=False, default=0)  # Default score is 0
 
    def __repr__(self):
        return f'<classification {self.classification_id}: {self.classification_description} : {self.classification_score}>'
    
class ClassificationFlags(Base):
    __tablename__ = "classification_flags"
    __table_args__ = {"schema": "winaudit"}
    
    transcription_id = Column(Integer, ForeignKey('winaudit.transcription.transcription_id'), primary_key=True)
    classification_id = Column(Integer, ForeignKey('winaudit.classification.classification_id'), primary_key=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    created_by = Column(String(200), nullable=False)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f'<classification_flag transcription_id={self.transcription_id}, classification_id={self.classification_id}>'

class LogEvents(Base):
    __tablename__ = "log_events"
    __table_args__ = {"schema": "winaudit"}
    
    event_id = Column(Integer, primary_key=True)
    event_type = Column(String(50), nullable=False) # transcription, classification, etc.
    event_source = Column(String(100), nullable=False) # e.g., 'audio file name ', 'transcrition_id', etc.
    event_description = Column(Text, nullable=False) # log message with error details
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    created_by = Column(String(100), nullable=True)
    
    def __repr__(self):
        return f'<LogEvent {self.event_id}: {self.event_type}>'


class CallMetrics(Base):
    """Call metrics calculated during transcription analysis."""
    __tablename__ = "call_metrics"
    __table_args__ = {"schema": "winaudit"}
    
    transcription_id = Column(Integer, ForeignKey('winaudit.transcription.transcription_id'), primary_key=True)
    total_silence_time = Column(Integer, nullable=True, default=0)
    silence_count = Column(Integer, nullable=True, default=0)
    talk_over_count = Column(Integer, nullable=True, default=0)
    talk_over_percentage = Column(Integer, nullable=True, default=0)
    speaker_talk_times = Column(Text, nullable=True)  # JSON string
    sentiment_score = Column(Integer, nullable=True)
    sentiment_label = Column(String(20), nullable=True)
    emotion_scores = Column(Text, nullable=True)  # JSON string
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f'<CallMetrics transcription_id={self.transcription_id}>'


class KeywordRule(Base):
    """Configurable keyword detection rules for anomaly detection."""
    __tablename__ = "keyword_rules"
    __table_args__ = {"schema": "winaudit"}
    
    rule_id = Column(Integer, primary_key=True)
    category = Column(String(50), nullable=False)  # escalation_risk, churn_risk, etc.
    keyword = Column(String(200), nullable=False)
    severity = Column(Integer, nullable=False, default=1)  # 1=low, 2=medium, 3=high
    action = Column(String(50), nullable=True)  # flag, alert, block
    is_active = Column(Integer, nullable=False, default=1)  # 1=active, 0=inactive
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)
    created_by = Column(String(100), nullable=True)
    
    def __repr__(self):
        return f'<KeywordRule {self.rule_id}: {self.category}/{self.keyword}>'


class AnomalyLog(Base):
    """Log of detected anomalies for analysis."""
    __tablename__ = "anomaly_log"
    __table_args__ = {"schema": "winaudit"}
    
    anomaly_id = Column(Integer, primary_key=True)
    transcription_id = Column(Integer, ForeignKey('winaudit.transcription.transcription_id'), nullable=False)
    anomaly_type = Column(String(50), nullable=False)  # keyword, compliance, model, statistical
    anomaly_details = Column(Text, nullable=True)  # JSON with details
    severity_score = Column(Integer, nullable=False, default=0)
    resolved = Column(Integer, nullable=False, default=0)  # 0=unresolved, 1=resolved
    resolved_by = Column(String(100), nullable=True)
    resolved_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    
    def __repr__(self):
        return f'<AnomalyLog {self.anomaly_id}: {self.anomaly_type}>'