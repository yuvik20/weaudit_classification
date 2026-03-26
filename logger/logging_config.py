import logging
from logging.handlers import RotatingFileHandler
import sys
from logger.db_handler import DbLoggingHandler
import os
from sqlalchemy import inspect
from apps.db.base import engine

LOG_PATH = "logs"
LOG_FILE = "classification.log"
def setup_logging():
   
    #root_logger.removeHandler(default_handler)
    formatter = logging.Formatter(
        '[%(asctime)s] %(levelname)s in %(module)s: %(message)s'
    )

    # Configure console handler with UTF-8 encoding for Unicode support (Hindi text)
    import io
    if sys.platform == 'win32':
        # On Windows, wrap stdout with UTF-8 encoding
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    os.makedirs(LOG_PATH, exist_ok=True)
    file_handler = RotatingFileHandler(f'{LOG_PATH}/{LOG_FILE}', maxBytes=50 * 1024 * 1024, backupCount=5)
    file_handler.setFormatter(formatter)

    #db_handler = DbLoggingHandler(app=app) 
    root_logger = logging.getLogger()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    #root_logger.addHandler(db_handler)
    root_logger.setLevel(logging.INFO)
    #app.logger.handlers = root_logger.handlers
    #app.logger.setLevel(logging.INFO)
    attach_db_logging()

#Attach db logger only after migration
def attach_db_logging():
    logger = logging.getLogger()
    inspector = inspect(engine)
    existing_tables = inspector.get_table_names(schema="winaudit")
    if 'log_events' in existing_tables:
        db_handler = DbLoggingHandler()
        db_handler.setLevel(logging.INFO)
        #db_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(db_handler)
        logger.addHandler(db_handler)
        logger.info("DB logging handler attached.")
    else:
            logger.warning("DB logging handler skipped — table not found.")

