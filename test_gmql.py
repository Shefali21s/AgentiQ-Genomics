from gmql_adapter import GMQLAdapter

adapter = GMQLAdapter()

result = adapter.execute_filter(
    chromosome="chr7",
    variant_classification="Missense_Mutation"
)

print("GMQL STATUS:")
print(result["status"])

print("\nGENERATED GMQL QUERY:")
print(result["query"])

print("\nMESSAGE:")
print(result["message"])