from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, StrictFloat, StrictInt


class ExperimentConfig(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,60}$")
    ml_model: Literal["Random Forest", "Gradient Boosting"]
    n_estimators: int = Field(ge=1, le=500)
    max_depth: Optional[int] = Field(default=None, ge=1, le=60)
    max_features: Union[Literal["all", "sqrt", "log2"], StrictInt, StrictFloat] = "all"
    target_column: str = Field(min_length=1)
    learning_rate: float = Field(default=0.1, gt=0, le=1)
    patience: Optional[int] = Field(default=None, ge=1)
    features: Optional[list[str]] = None
