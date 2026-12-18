"""结构化输出的 Pydantic 校验模型。"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ExtractOutput(BaseModel):
    order_id: Optional[str] = Field(default=None)
    issue_type: Literal["质量故障", "物流异常", "退换货", "咨询其他"]
    urgency: Literal["高", "中", "低"]


class ClassifyOutput(BaseModel):
    sentiment: Literal["正面", "中性", "负面"]
    reason: str = Field(min_length=2, max_length=120)
