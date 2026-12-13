from typing import List, Optional
from pydantic import BaseModel


class SourceLocation(BaseModel):
    """מיקום המקור של הפריט בקובץ התיעוד."""
    tool: str
    file: str
    anchor: Optional[str] = None
    line_range: Optional[List[int]] = None


class DecisionItem(BaseModel):
    """החלטה טכנית שהתקבלה בפרויקט."""
    id: str
    title: str
    summary: str
    tags: List[str] = []
    source: SourceLocation
    observed_at: Optional[str] = None


class RuleItem(BaseModel):
    """כלל או הנחיית פיתוח שיש לפעול לפיהם."""
    id: str
    rule: str
    scope: str
    notes: Optional[str] = None
    source: SourceLocation
    observed_at: Optional[str] = None


class WarningItem(BaseModel):
    """אזהרה או אזור רגיש שאין לשנות ללא בדיקה."""
    id: str
    area: str
    message: str
    severity: str = "medium"
    source: SourceLocation
    observed_at: Optional[str] = None


class ExtractedItems(BaseModel):
    """מבנה העל של כל הפריטים המחולצים מקבצי התיעוד."""
    decisions: List[DecisionItem] = []
    rules: List[RuleItem] = []
    warnings: List[WarningItem] = []