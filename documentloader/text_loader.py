from langchain_community.document_loaders import TextLoader

loader = TextLoader("cricket.txt",encoding='utf-8')

document = loader.load()
print(type(document))
print(len(document))
print(document[0])