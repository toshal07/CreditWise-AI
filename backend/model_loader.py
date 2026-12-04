import json
import logging
import joblib
from backend import config
from ml.features import FEATURES

logger = logging.getLogger(__name__)

class ModelStore:
    def __init__(self):
        self.pipeline = None
        self.metadata = None
        self.error = 'Model not trained. Add dataset/raw/application_train.csv, run python -m ml.train, then restart the API.'

    def load(self):
        self.pipeline = None
        self.metadata = None
        if not config.MODEL_PATH.exists() or not config.METADATA_PATH.exists():
            logger.info(self.error)
            return
        try:
            metadata = json.loads(config.METADATA_PATH.read_text(encoding='utf-8'))
            if metadata['feature_names'] != FEATURES:
                raise ValueError('Saved model schema does not match the API.')
            pipeline = joblib.load(config.MODEL_PATH)
            if not hasattr(pipeline, 'predict_proba') or list(pipeline.classes_) != [0, 1]:
                raise ValueError('Model must expose binary probabilities for classes 0 and 1.')
            if not 0 < metadata['threshold'] < 1:
                raise ValueError('Invalid classification threshold.')
            self.metadata, self.pipeline = metadata, pipeline
            self.error = ''
        except Exception:
            logger.exception('Model artifact could not be loaded')
            self.error = 'Model artifact could not be loaded. Check API logs and regenerate compatible artifacts.'

store = ModelStore()
