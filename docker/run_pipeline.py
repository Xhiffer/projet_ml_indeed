"""Run the whole analysis: unzip the raw data, run the NLP notebook, then the ML notebook.

Usage: python docker/run_pipeline.py [--ml-only]
  --ml-only  skip the NLP notebook (reuses the existing topic_20.csv)

Executed notebooks are saved in place (with their outputs), and the regenerated
data_preprocessing_v12.csv is zipped back into data_preprocessing_v12.7z.
"""
import os
import subprocess
import sys
import time

import py7zr


def unzip(archive, member):
    if not os.path.exists(member):
        print(f"Extracting {member} from {archive}")
        with py7zr.SevenZipFile(archive) as z:
            z.extract(targets=[member])


def run_notebook(path):
    start = time.time()
    print(f"Running {path} ...", flush=True)
    subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=-1", path], check=True)
    print(f"  done in {(time.time() - start) / 60:.1f} min", flush=True)


unzip("indeed6.7z", "indeed6.json")
if "--ml-only" not in sys.argv:
    run_notebook("PreprocessingNLP.ipynb")              # -> topic_20.csv
run_notebook("Preprocessing_Machine_Learning.ipynb")    # -> data_preprocessing_v12.csv, models, flask_api/data/

print("Updating data_preprocessing_v12.7z")
with py7zr.SevenZipFile("data_preprocessing_v12.7z", "w") as z:
    z.write("data_preprocessing_v12.csv")
print("Pipeline finished")
