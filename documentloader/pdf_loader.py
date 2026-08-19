from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("Agile.pdf")

document = loader.load()
print(document)