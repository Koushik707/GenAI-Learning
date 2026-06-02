from langchain_community.document_loaders import Docx2txtLoader, UnstructuredWordDocumentLoader

#Method 1: Using DocxTxtLoader

try:
    docx_loader = Docx2txtLoader("data/docs/Org_sales_data.docx")
    docs = docx_loader.load()
    print(f"Loaded {len(docs)} document(s)")
    print(f"Content Preview: {docs[0].page_content[:200]}...")
    print(f"Metadata: {docs[0].metadata}")
except Exception as e:
    print(f"Error occured: {e}")


#Method 2: UnstructuredWordDocumentLoader

try:
    unstructured_loader = UnstructuredWordDocumentLoader("data/docs/Org_sales_data.docx", mode="elements")
    unstructured_docs = unstructured_loader.load()

    print(f"Loaded {len(unstructured_docs)} elements")
    
    for i, doc in enumerate(unstructured_docs[:3]):
        print(f"Element {i+1}")
        print(f"Type: {doc.metadata.get('category', 'unknown')}")
        print(f"Content: {doc.page_content[:100]}...")

except Exception as e:
    print(f"Error occured: {e}")