from pydantic import BaseModel, Field

# Represents a single piece of proof pointing back to the PDF
class Citation(BaseModel):
    source_file: str = Field(description="Exact PDF filename where the quote was found.")
    page_number: int = Field(description="Exact page number where the quote appears.")
    exact_quote: str = Field(description="Short verbatim quote supporting the answer.")

# The final structured JSON structure that OpenAI is forced to return
class GroundedResponse(BaseModel):
    is_answered_from_context: bool = Field(
        description="True ONLY if the retrieved PDF excerpts clearly answer the question."
    )
    answer: str = Field(
        description="Accurate answer grounded strictly in the provided context."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Supporting quotes and page numbers. Empty if is_answered_from_context is False."
    )

# Defines the JSON payload expected when a user calls POST /ask
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The user's policy question.")
    filter_by_file: str | None = Field(
        default=None,
        description="Optional: Pass a specific PDF filename to search only that document."
    )
