"""One transformation implementation shared by training and saved inference."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC = ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
           'DAYS_BIRTH', 'DAYS_EMPLOYED', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS',
           'REGION_RATING_CLIENT', 'DAYS_REGISTRATION', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
CATEGORICAL = ['NAME_EDUCATION_TYPE', 'NAME_INCOME_TYPE', 'OCCUPATION_TYPE',
               'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY']
FEATURES = NUMERIC + CATEGORICAL
DERIVED = ['CREDIT_TO_INCOME_RATIO', 'ANNUITY_TO_INCOME_RATIO', 'GOODS_TO_CREDIT_RATIO', 'AGE_YEARS', 'EMPLOYMENT_YEARS']

class FinancialFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        return self

    def transform(self, X):
        x = pd.DataFrame(X).reindex(columns=FEATURES).copy()
        for col in NUMERIC:
            x[col] = pd.to_numeric(x[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        x['DAYS_EMPLOYED'] = x['DAYS_EMPLOYED'].mask(x['DAYS_EMPLOYED'] > 0)
        x['CREDIT_TO_INCOME_RATIO'] = x.AMT_CREDIT / x.AMT_INCOME_TOTAL.replace(0, np.nan)
        x['ANNUITY_TO_INCOME_RATIO'] = x.AMT_ANNUITY / x.AMT_INCOME_TOTAL.replace(0, np.nan)
        x['GOODS_TO_CREDIT_RATIO'] = x.AMT_GOODS_PRICE / x.AMT_CREDIT.replace(0, np.nan)
        x['AGE_YEARS'] = -x.DAYS_BIRTH / 365.25
        x['EMPLOYMENT_YEARS'] = -x.DAYS_EMPLOYED / 365.25
        for col in CATEGORICAL:
            x[col] = x[col].fillna('Unknown').astype(str)
        return x.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES + DERIVED, dtype=object)
