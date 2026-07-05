class RagPipeline:
    """Placeholder for ingestion, indexing, and retrieval pipeline logic."""

    def retrieve_context(self, query: str) -> list[str]:
        if not query.strip():
            return []
        return ["Placeholder context chunk"]
