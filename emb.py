from langchain_huggingface import HuggingFaceEmbeddings
emd=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector=emd.embed_query("My Name Is Lakhan")
print(vector)