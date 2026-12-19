from collections.abc import Sequence
from typing import Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Vertical = Literal["Goods", "Transport", "Realty", "Services"]
VERTICALS = get_args(Vertical)
NO_PRICE = "NONE"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    side: bool
    text: str


class Dialogue(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    chat_id: str
    vertical: Vertical
    messages: tuple[Message, ...] = Field(min_length=1)

    @field_validator("chat_id")
    @classmethod
    def validate_chat_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("chat_id must not be blank")
        return value


class LabeledDialogue(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    dialogue: Dialogue
    target: str

    @field_validator("target")
    @classmethod
    def validate_target(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("target must not be blank")
        return value


class PriceCandidate(BaseModel):
    """Half-open character span in one buyer message."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    message_index: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        if self.end <= self.start:
            raise ValueError("Candidate must be a non-empty span")
        return self

    def extract(self, messages: Sequence[Message]) -> str:
        if self.message_index >= len(messages):
            raise ValueError("Candidate message_index is out of bounds")
        message = messages[self.message_index]
        if message.side or self.end > len(message.text):
            raise ValueError("Candidate must be inside a buyer message")
        return message.text[self.start : self.end]
