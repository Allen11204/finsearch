from opensearchpy import helpers

import models.embeddings as embeddings
from config import INDEX_NAME, get_client
from indexing.embed import DEFAULT_OUTPUT, load_embedded

client = get_client()

# Vectors are produced by `python -m indexing.embed`; nothing is embedded here, so
# re-indexing (e.g. after changing the mapping) is fast and never touches the model.
# load_embedded() raises if the file's vectors don't match the dimension and model name 
# that the index was built for.
meta, records = load_embedded(
    DEFAULT_OUTPUT,
    expected_model="BAAI/bge-small-en-v1.5",
    expected_dim=embeddings.DIMENSION,
)
print(f"Loaded {meta['count']} embedded passages ({meta['model']}, {meta['dim']}-d)")

# Use the record id as the document _id, so re-running overwrites instead of duplicating
actions = [{"_index": INDEX_NAME, "_id": record["id"], "_source": record} for record in records]

success, errors = helpers.bulk(client, actions)
print("Indexed:", success, "| errors:", errors)

# New documents become searchable after a refresh (OpenSearch does this every 1s by default)
client.indices.refresh(index=INDEX_NAME)
print("Documents in index:", client.count(index=INDEX_NAME)["count"])