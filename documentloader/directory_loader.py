from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader,TextLoader

#pdf_loader
pdf_loader = DirectoryLoader(
    path='books',
    glob='*.pdf',
    loader_cls=PyPDFLoader,
)

#Txt Loader
txt_loader = DirectoryLoader(
    path = 'books',
    glob = '*.txt',
    loader_cls = TextLoader
)

# Load documents
pdf_docs = pdf_loader.lazy_load()
txt_docs = txt_loader.lazy_load()

for document in pdf_docs:
    print(document.metadata)

for document in txt_docs:
    print(document.metadata)

