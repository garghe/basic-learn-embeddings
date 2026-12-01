"""
Hello world: embeddings + a vector database, using video segments.

Setup (once):
    pip install -r requirements.txt

Run:
    python test-embed.py

The embedding model (about 90 MB) downloads on first run, then works offline.
No GPU or server needed: the vector DB is saved to a local folder.
"""

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION = "video_segments"

# Results scoring below this are treated as "not a match" and hidden.
# With this model, real matches score about 0.4-0.7; unrelated clips about 0.1-0.3.
MIN_SCORE = 0.35

# 1. Load a small local embedding model (text in, numbers out)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Some example video segments.
#    In the real system these descriptions come from Qwen3-VL + Whisper.
#    asset_id + timecodes are the "address" that links back to the video.
segments = [
    {"asset_id": "MAM-1001", "tc_in": "10:02:14:05", "tc_out": "10:02:31:12",
     "description": "Striker scores and runs to the corner flag, team mates pile on"},
    {"asset_id": "MAM-1001", "tc_in": "10:15:40:00", "tc_out": "10:15:52:10",
     "description": "Goalkeeper dives low to his left and saves the penalty"},
    {"asset_id": "MAM-1002", "tc_in": "09:00:05:00", "tc_out": "09:00:18:20",
     "description": "Heavy rain over Westminster, commuters under umbrellas"},
    {"asset_id": "MAM-1002", "tc_in": "09:01:10:00", "tc_out": "09:01:22:00",
     "description": "Storm waves crash against a harbour wall"},
    {"asset_id": "MAM-1003", "tc_in": "10:00:30:00", "tc_out": "10:00:41:15",
     "description": "Courier rings the doorbell and hands over a box"},
    {"asset_id": "MAM-1003", "tc_in": "10:03:00:00", "tc_out": "10:03:45:00",
     "description": "Two presenters chat on a studio sofa"},
    {"asset_id": "MAM-1004", "tc_in": "23:59:50:00", "tc_out": "00:00:20:00",
     "description": "Fireworks explode over the Thames at midnight"},
    {"asset_id": "MAM-1004", "tc_in": "23:59:30:00", "tc_out": "23:59:50:00",
     "description": "Crowd on the embankment counts down to the new year"},
]

# 3. EMBED: turn each description into a vector (a list of numbers)
vectors = model.encode([s["description"] for s in segments])
print(f"\nEach description became a vector of {len(vectors[0])} numbers.")
print(f"First 5 numbers of segment 1: {[round(float(x), 3) for x in vectors[0][:5]]}\n")

# 4. STORE: save vectors + their "address" (payload) in the vector DB
client = QdrantClient(path="./vector_db")  # local folder, no server
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
client.create_collection(
    COLLECTION,
    vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
)
client.upsert(
    COLLECTION,
    points=[
        PointStruct(id=i, vector=vec.tolist(), payload=seg)
        for i, (vec, seg) in enumerate(zip(vectors, segments))
    ],
)
print(f"Stored {len(segments)} segments in the vector DB.\n")


# 5. RETRIEVE: embed the question the same way, find the nearest vectors
def search(question, top_k=3):
    query_vector = model.encode(question).tolist()
    hits = client.query_points(
        COLLECTION, query=query_vector, limit=top_k, score_threshold=MIN_SCORE
    ).points
    print(f'Q: "{question}"')
    if not hits:
        print(f"   No matches (nothing scored {MIN_SCORE} or higher)")
    for hit in hits:
        s = hit.payload
        print(f"   {hit.score:.2f}  {s['asset_id']}  {s['tc_in']} -> {s['tc_out']}  "
              f"{s['description']}")
    print()


# Note: none of these questions share key words with the best answer.
search("players celebrating after scoring")
search("a package being delivered")
search("bad weather in London")
search("new year celebrations")

# Try your own
while True:
    q = input("Ask your own question (Enter to quit): ").strip()
    if not q:
        break
    search(q)

client.close()
