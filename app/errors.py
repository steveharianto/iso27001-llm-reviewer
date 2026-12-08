class DocumentNotFoundError(Exception):
    """Raised when a requested document file_id is not present in the vector store."""

    def __init__(self, file_id: str):
        self.file_id = file_id
        super().__init__(f"Document '{file_id}' has not been ingested.")


class InvalidDocumentError(Exception):
    """Raised when an uploaded file or PDF cannot be validated or extracted."""


class LLMConfigurationError(Exception):
    """Raised when required LLM configuration (such as OPENROUTER_API_KEY) is missing."""


class LLMResponseError(Exception):
    """Raised when the LLM returns malformed or schema-invalid output."""
