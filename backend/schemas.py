from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Score = Annotated[float, Field(ge=0, le=1)]
Category = Annotated[str, Field(min_length=1, max_length=100)]

class Applicant(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    AMT_INCOME_TOTAL: float = Field(gt=0, le=100_000_000)
    AMT_CREDIT: float = Field(gt=0, le=100_000_000)
    AMT_ANNUITY: float = Field(gt=0, le=10_000_000)
    AMT_GOODS_PRICE: float = Field(gt=0, le=100_000_000)
    DAYS_BIRTH: int = Field(ge=-36525, le=-6574)
    DAYS_EMPLOYED: int | None = Field(default=None, ge=-29220, le=0)
    CNT_CHILDREN: int = Field(ge=0, le=20)
    CNT_FAM_MEMBERS: float = Field(ge=1, le=30)
    REGION_RATING_CLIENT: int = Field(ge=1, le=3)
    DAYS_REGISTRATION: int = Field(ge=-36525, le=0)
    EXT_SOURCE_1: Score | None = None
    EXT_SOURCE_2: Score | None = None
    EXT_SOURCE_3: Score | None = None
    NAME_EDUCATION_TYPE: Category
    NAME_INCOME_TYPE: Category
    OCCUPATION_TYPE: Category
    NAME_FAMILY_STATUS: Category
    NAME_HOUSING_TYPE: Category
    FLAG_OWN_CAR: Literal['Y', 'N']
    FLAG_OWN_REALTY: Literal['Y', 'N']

    @model_validator(mode='after')
    def coherent_values(self):
        if self.DAYS_EMPLOYED is not None and -self.DAYS_EMPLOYED > -self.DAYS_BIRTH - 14*365:
            raise ValueError('Employment duration exceeds working age.')
        if self.CNT_FAM_MEMBERS < self.CNT_CHILDREN + 1:
            raise ValueError('Family members must include the applicant and children.')
        return self

class BatchRequest(BaseModel):
    applicants: list[Applicant] = Field(min_length=1, max_length=100)
