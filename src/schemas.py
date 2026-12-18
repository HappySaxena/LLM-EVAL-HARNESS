from typing import Literal
from pydantic import BaseModel, Field

CategoryType = Literal["factual", "multi_hop", "unanswerable", "contradictory", "tabular"]
DifficultyType = Literal["easy", "medium", "hard"]


class GoldEvalSample(BaseModel):
    id: str = Field(..., examples=["eval_0001"])
    category: CategoryType
    difficulty: DifficultyType
    question: str
    ideal_answer: str
    expected_source_chunk_ids: list[str]
    expected_abstention: bool = False
    required_output_schema: str = "QAWithCitations"


class QAWithCitations(BaseModel):
    answer: str = Field(..., description="Grounded answer based strictly on retrieved context.")
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Exact IDs of chunks that directly support the answer."
    )
    abstained: bool = Field(
        default=False,
        description="True if the provided context does not contain enough evidence to answer."
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Brief explanation if abstained is True."
    )