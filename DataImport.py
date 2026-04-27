import os
import kagglehub

os.environ["KAGGLEHUB_CACHE"] = "/mnt/data/techmindz/TechMindz_Files/TM_AI_Env/Test_CSV"
path = kagglehub.dataset_download("banuprasadb/visdrone-dataset")
print("Files are located at:", path)
