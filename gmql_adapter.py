
from dataclasses import dataclass
from typing import Optional


@dataclass
class GMQLAdapter:
    dataset_name: str = "TCGA_KIRC_MUTATIONS"
    endpoint: Optional[str] = None

    @staticmethod
    def _quote(value):
        value = str(value).replace("'", "''")
        return f"'{value}'"

    def build_filter_query(
        self,
        chromosome,
        variant_classification=None
    ):
        predicates = [
            f"Chromosome == {self._quote(chromosome)}"
        ]

        if variant_classification is not None:
            predicates.append(
                "Variant_Classification == "
                + self._quote(variant_classification)
            )

        region_filter = " AND ".join(predicates)

        return (
            "FILTERED = SELECT("
            f"region: {region_filter}"
            f") {self.dataset_name};"
        )

    def execute_filter(
        self,
        chromosome,
        variant_classification=None
    ):
        query = self.build_filter_query(
            chromosome,
            variant_classification
        )

        if self.endpoint is None:
            return {
                "status": "not_configured",
                "query": query,
                "message": (
                    "GMQL query generated successfully, "
                    "but no live GMQL endpoint is configured."
                )
            }

        return {
            "status": "endpoint_pending",
            "query": query,
            "endpoint": self.endpoint,
            "message": (
                "A deployment-specific GMQL execution method "
                "must be configured for this endpoint."
            )
        }
