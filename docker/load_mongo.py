"""Load the scraped job ads (indeed6.7z -> indeed6.json) into MongoDB indeed2.indeed6."""
import json
import os
import tempfile

import py7zr
from pymongo import MongoClient

client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017"))
collection = client["indeed2"]["indeed6"]

with tempfile.TemporaryDirectory() as tmp:
    with py7zr.SevenZipFile("indeed6.7z") as archive:
        archive.extract(path=tmp, targets=["indeed6.json"])
    with open(os.path.join(tmp, "indeed6.json"), encoding="utf-8") as f:
        ads = [json.loads(line) for line in f if line.strip()]

collection.drop()
collection.insert_many(ads)
print(f"Loaded {collection.count_documents({})} job ads into indeed2.indeed6")
