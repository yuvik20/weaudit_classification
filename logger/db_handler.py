import logging
from apps.db.base import SessionLocal
from apps.db.models import LogEvents
from constants import CLASSIFICATION_ID

class DbLoggingHandler(logging.Handler):
    def __init__(self):
        super().__init__()

    def emit(self, record : logging.LogRecord):
        session = SessionLocal()
        try:
            #Can extract extra info like below
            classification_id = getattr(record, CLASSIFICATION_ID, None)
            log_entry = LogEvents(
                event_type = 'classification', #Note this should be part of message or metadata
                event_source = record.module,
                event_description = record.getMessage(),
                #created_at=record.asctime,
                created_by='service'
            )
            session.add(log_entry)
            session.commit()
        except Exception as e:
            self.handleError(record)
        finally:
            session.close()