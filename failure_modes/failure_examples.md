# Failure Mode Examples

This document contains representative examples of each failure category.

## Dense < BM25

Cases where BM25 retrieves relevant documents but Dense fails

**Total cases:** 132

### Example 1

**Query ID:** 75864073

**Query Text:**
```
Use of UnstructuredPDFLoader unstructured package not found, please install it with `pip install unstructured I just have a newly created Environment in Anaconda (conda 22.9.0 and Python 3.10.10). Then I proceed to install langchain (pip install langchain if I try conda install langchain it does not work). According to the quickstart guide I have to install one model provider so I install openai (pip install openai).
Then I enter to the python console and try to load a PDF using the class UnstructuredPDFLoader and I get the following error. What the problem could be?
(langchain) C:\Users\user>python
Python 3.10.10 | packaged by Anaconda, Inc. | (main, Mar 21 2023, 18:39:17) [MSC v.1916 64 bit (AMD64)] on win32
>>> from langchain.document_loaders import UnstructuredPDFLoader
>>> loader = UnstructuredPDFLoader("C:\\<path-to-data>\\data\\name-of-file.pdf")
Traceback (most recent call last):
  File "C:\<path-to-anaconda>\envs\langchain\lib\site-packages\langchain\document_loaders\unstructured.py", line 32, in __init__
    import unstructured  # noqa:F401
ModuleNotFoundError: No module named 'unstructured'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "C:\<path-to-anaconda>\envs\langchain\lib\site-packages\langchain\document_loaders\unstructured.py", line 90, in __init__
    super().__init__(mode=mode, **unstructured_kwargs)
  File "C:\<path-to-anaconda>\envs\langchain\lib\site-packages\langchain\document_loaders\unstructured.py", line 34, in __init__
    raise ValueError(
ValueError: unstructured package not found, please install it with `pip install unstructured`


```

**Query Type:** `version_numeric`

**Failure Cause:** `VER` – Version/numeric literal

**Relevant Documents Retrieved (top-10):**
- BM25: 2
- Dense: 0
- Hybrid: 2

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/libs/community/langchain_community/document_loaders/pdf.py_0_8991` (rel=0)
2. [R] `langchain/docs/docs/integrations/providers/unstructured.mdx_0_8234` (rel=1)
3. [R] `langchain/docs/docs/integrations/document_loaders/unstructured_file.ipynb_0_6645` (rel=1)
4. [ ] `langchain/docs/docs/integrations/document_loaders/unstructured_pdfloader.ipynb_0_3273` (rel=0)
5. [ ] `langchain/libs/community/langchain_community/document_loaders/unstructured.py_0_9168` (rel=0)

**Dense:**
1. [ ] `langchain/libs/community/langchain_community/document_loaders/rspace.py_0_4859` (rel=0)
2. [ ] `langchain/docker/Dockerfile.base_0_44` (rel=0)
3. [ ] `langchain/docs/docs/versions/v0_2/deprecations.mdx_7335_14310` (rel=0)
4. [ ] `langchain/libs/community/langchain_community/agents/openai_assistant/base.py_0_3705` (rel=0)
5. [ ] `langchain/docs/docs/how_to/document_loader_web.ipynb_14019_18994` (rel=0)

**Hybrid RRF:**
1. [R] `langchain/docs/docs/integrations/providers/unstructured.mdx_0_8234` (rel=1)
2. [ ] `langchain/templates/rag-semi-structured/README.md_0_2525` (rel=0)
3. [ ] `langchain/docs/docs/how_to/document_loader_web.ipynb_14019_18994` (rel=0)
4. [ ] `langchain/templates/extraction-openai-functions/README.md_0_2268` (rel=0)
5. [ ] `langchain/docs/docs/how_to/document_loader_pdf.ipynb_7517_14362` (rel=0)

---

### Example 2

**Query ID:** 76292501

**Query Text:**
```
Query existing Pinecone index without re-loading the context data I'm learning Langchain and vector databases.
Following the original documentation I can read some docs, update the database and then make a query.
https://python.langchain.com/en/harrison-docs-refactor-3-24/modules/indexes/vectorstores/examples/pinecone.html
I want to access the same index and query it again, but without re-loading the embeddings and adding the vectors again to the ddbb.
How can I generate the same docsearch object without creating new vectors?
# Load source Word doc
loader = UnstructuredWordDocumentLoader("C:/Users/ELECTROPC/utilities/openai/data_test.docx", mode="elements")
data = loader.load()

# Text splitting
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
texts = text_splitter.split_documents(data)

# Upsert vectors to Pinecone Index
pinecone.init(
    api_key=PINECONE_API_KEY,  # find at app.pinecone.io
    environment=PINECONE_API_ENV
)
index_name = "mlqai"
embeddings = OpenAIEmbeddings(openai_api_key=os.environ['OPENAI_API_KEY'])

docsearch = Pinecone.from_texts([t.page_content for t in texts], embeddings, index_name=index_name)


# Query
llm = OpenAI(temperature=0, openai_api_key=os.environ['OPENAI_API_KEY'])
chain = load_qa_chain(llm, chain_type="stuff")

query = "que sabes de los patinetes?"
docs = docsearch.similarity_search(query)
answer = chain.run(input_documents=docs, question=query)
print(answer)


```

**Query Type:** `acronym_symbol`

**Failure Cause:** `ACR` – Acronym/symbol mismatch

**Relevant Documents Retrieved (top-10):**
- BM25: 1
- Dense: 0
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/docs/docs/integrations/vectorstores/dingo.ipynb_0_6691` (rel=0)
2. [R] `openai-cookbook/examples/How_to_build_a_tool-using_agent_with_Langchain.ipynb_0_7697` (rel=1)
3. [ ] `langchain-nextjs-template/data/DefaultRetrievalText.ts_15_7898` (rel=0)
4. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_pinecone.py_0_8398` (rel=0)
5. [ ] `langchain/docs/docs/integrations/vectorstores/ecloud_vector_search.ipynb_0_7288` (rel=0)

**Dense:**
1. [ ] `llama_index/llama-index-legacy/llama_index/legacy/vector_stores/pinecone.py_4643_12106` (rel=0)
2. [ ] `llama_index/llama-index-integrations/vector_stores/llama-index-vector-stores-pinecone/llama_index/vector_stores/pinecone/base.py_4822_13870` (rel=0)
3. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_tidb_vector.py_6891_12895` (rel=0)
4. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_documentdb.py_10048_13642` (rel=0)
5. [ ] `langchain/docs/docs/integrations/providers/pinecone.mdx_0_1088` (rel=0)

**Hybrid RRF:**
1. [ ] `llama_index/llama-index-integrations/vector_stores/llama-index-vector-stores-pinecone/llama_index/vector_stores/pinecone/base.py_4822_13870` (rel=0)
2. [ ] `langchain/docs/docs/how_to/vectorstores.mdx_0_5549` (rel=0)
3. [ ] `llama_index/docs/docs/module_guides/indexing/vector_store_index.md_0_5694` (rel=0)
4. [ ] `langchain/docs/docs/integrations/vectorstores/dingo.ipynb_0_6691` (rel=0)
5. [ ] `llama_index/llama-index-legacy/llama_index/legacy/vector_stores/pinecone.py_4643_12106` (rel=0)

---

### Example 3

**Query ID:** 76313568

**Query Text:**
```
TypeError: issubclass() arg 1 must be a class when importing langchain in Flask I am doing a microservice with a document loader, and the app can't launch at the import level, when trying to import langchain's UnstructuredMarkdownLoader
$ flask --app main run --debug
Traceback (most recent call last):
  File "venv/bin/flask", line 8, in <module>
    sys.exit(main())
  File "venv/lib/python3.9/site-packages/flask/cli.py", line 1063, in main
    cli.main()
  File "venv/lib/python3.9/site-packages/click/core.py", line 1055, in main
    rv = self.invoke(ctx)
  File "venv/lib/python3.9/site-packages/click/core.py", line 1657, in invoke
    return _process_result(sub_ctx.command.invoke(sub_ctx))
  File "venv/lib/python3.9/site-packages/click/core.py", line 1404, in invoke
    return ctx.invoke(self.callback, **ctx.params)
  File "venv/lib/python3.9/site-packages/click/core.py", line 760, in invoke
    return __callback(*args, **kwargs)
  File "venv/lib/python3.9/site-packages/click/decorators.py", line 84, in new_func
    return ctx.invoke(f, obj, *args, **kwargs)
  File "venv/lib/python3.9/site-packages/click/core.py", line 760, in invoke
    return __callback(*args, **kwargs)
  File "venv/lib/python3.9/site-packages/flask/cli.py", line 911, in run_command
    raise e from None
  File "venv/lib/python3.9/site-packages/flask/cli.py", line 897, in run_command
    app = info.load_app()
  File "venv/lib/python3.9/site-packages/flask/cli.py", line 308, in load_app
    app = locate_app(import_name, name)
  File "venv/lib/python3.9/site-packages/flask/cli.py", line 218, in locate_app
    __import__(module_name)
  File "main.py", line 5, in <module>
    from lc_indexer import index_documents
  File "lc_indexer.py", line 5, in <module>
    from langchain.document_loaders import UnstructuredMarkdownLoader
  File "venv/lib/python3.9/site-packages/langchain/__init__.py", line 6, in <module>
    from langchain.agents import MRKLChain, ReActChain, SelfAskWithSearchChain
  File "venv/lib/python3.9/site-packages/langchain/agents/__init__.py", line 2, in <module>
    from langchain.agents.agent import (
  File "venv/lib/python3.9/site-packages/langchain/agents/agent.py", line 16, in <module>
    from langchain.agents.tools import InvalidTool
  File "venv/lib/python3.9/site-packages/langchain/agents/tools.py", line 8, in <module>
    from langchain.tools.base import BaseTool, Tool, tool
  File "venv/lib/python3.9/site-packages/langchain/tools/__init__.py", line 42, in <module>
    from langchain.tools.vectorstore.tool import (
  File "venv/lib/python3.9/site-packages/langchain/tools/vectorstore/tool.py", line 13, in <module>
    from langchain.chains import RetrievalQA, RetrievalQAWithSourcesChain
  File "venv/lib/python3.9/site-packages/langchain/chains/__init__.py", line 2, in <module>
    from langchain.chains.api.base import APIChain
  File "venv/lib/python3.9/site-packages/langchain/chains/api/base.py", line 13, in <module>
    from langchain.chains.api.prompt import API_RESPONSE_PROMPT, API_URL_PROMPT
  File "venv/lib/python3.9/site-packages/langchain/chains/api/prompt.py", line 2, in <module>
    from langchain.prompts.prompt import PromptTemplate
  File "venv/lib/python3.9/site-packages/langchain/prompts/__init__.py", line 3, in <module>
    from langchain.prompts.chat import (
  File "venv/lib/python3.9/site-packages/langchain/prompts/chat.py", line 10, in <module>
    from langchain.memory.buffer import get_buffer_string
  File "venv/lib/python3.9/site-packages/langchain/memory/__init__.py", line 28, in <module>
    from langchain.memory.vectorstore import VectorStoreRetrieverMemory
  File "venv/lib/python3.9/site-packages/langchain/memory/vectorstore.py", line 10, in <module>
    from langchain.vectorstores.base import VectorStoreRetriever
  File "venv/lib/python3.9/site-packages/langchain/vectorstores/__init__.py", line 2, in <module>
    from langchain.vectorstores.analyticdb import AnalyticDB
  File "venv/lib/python3.9/site-packages/langchain/vectorstores/analyticdb.py", line 16, in <module>
    from langchain.embeddings.base import Embeddings
  File "venv/lib/python3.9/site-packages/langchain/embeddings/__init__.py", line 19, in <module>
    from langchain.embeddings.openai import OpenAIEmbeddings
  File "venv/lib/python3.9/site-packages/langchain/embeddings/openai.py", line 67, in <module>
    class OpenAIEmbeddings(BaseModel, Embeddings):
  File "pydantic/main.py", line 197, in pydantic.main.ModelMetaclass.__new__
  File "pydantic/fields.py", line 506, in pydantic.fields.ModelField.infer
  File "pydantic/fields.py", line 436, in pydantic.fields.ModelField.__init__
  File "pydantic/fields.py", line 552, in pydantic.fields.ModelField.prepare
  File "pydantic/fields.py", line 663, in pydantic.fields.ModelField._type_analysis
  File "pydantic/fields.py", line 808, in pydantic.fields.ModelField._create_sub_type
  File "pydantic/fields.py", line 436, in pydantic.fields.ModelField.__init__
  File "pydantic/fields.py", line 552, in pydantic.fields.ModelField.prepare
  File "pydantic/fields.py", line 668, in pydantic.fields.ModelField._type_analysis
  File "/home/my_username/.pyenv/versions/3.9.16/lib/python3.9/typing.py", line 852, in __subclasscheck__
    return issubclass(cls, self.__origin__)
TypeError: issubclass() arg 1 must be a class

Here is the content of lc_indexer.py where the langchain imports occur
# INDEX DOCUMENTS
import os
from os.path import join, isfile

from langchain.document_loaders import UnstructuredMarkdownLoader
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import TokenTextSplitter, CharacterTextSplitter
from langchain.vectorstores import Chroma


def index_documents(source_directories: list[str], persist_directory: str, chunk_size: int = 1000,
                    chunk_overlap: int = 15):
    """
    Indexe les documents venant des répertoires fournis

    :param source_directories: list[str]
    :param persist_directory: str
    :param chunk_size: int = 1000
    :param chunk_overlap: int = 15
    :return:
    """

    only_files = []
    for directory in source_directories:
        my_path = f'{directory}'
        for f in os.listdir(my_path):
            if isfile(join(my_path, f)):
                only_files.append(f'{my_path}/{f}')

    embeddings = OpenAIEmbeddings()
    for file in only_files:
        index_file_to_chroma(file, persist_directory, embeddings, chunk_size, chunk_overlap)


def index_file_to_chroma(file: str, persist_directory: str, embeddings: OpenAIEmbeddings, chunk_size: int, chunk_overlap: int):
    """
    Indexe un document dans Chroma

    :param embeddings: OpenAIEmbeddings
    :param file: str
    :param persist_directory: str
    :param chunk_size: int
    :param chunk_overlap: int
    :return:
    """

    loader = UnstructuredMarkdownLoader(file_path=file, encoding='utf8')
    docs = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=0)
    pages = text_splitter.split_documents(docs)
    text_splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = text_splitter.split_documents(pages)
    db = Chroma.from_documents(texts, embeddings, persist_directory=persist_directory)
    db.persist()
    print(f'Indexed file {file} for module {persist_directory}')
    db = None
# /INDEX DOCUMENTS

This file has been copied from a test project where no such error occurs at all when trying it but it was tested from the CLI so it may change something here.
Already tried copying those functions and the imports into the main.py file, but I get the same error.
I have tried commenting the import of lc_indexer.py and the call to the index_documents function in the main.py, and it launches no problem.
What is the root of the problem here? Langchain requirements have been installed

```

**Query Type:** `version_numeric`

**Failure Cause:** `VER` – Version/numeric literal

**Relevant Documents Retrieved (top-10):**
- BM25: 1
- Dense: 0
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/cookbook/fireworks_rag.ipynb_5606_11528` (rel=0)
2. [ ] `langchain/docs/docs/integrations/vectorstores/weaviate.ipynb_21914_28992` (rel=0)
3. [ ] `langchain/docs/docs/integrations/vectorstores/weaviate.ipynb_28993_36303` (rel=0)
4. [ ] `langchain/docs/docs/integrations/tools/bearly.ipynb_0_6463` (rel=0)
5. [ ] `langchain/docs/docs/integrations/vectorstores/weaviate.ipynb_0_7113` (rel=0)

**Dense:**
1. [ ] `langchain/libs/cli/langchain_cli/integration_template/integration_template/document_loaders.py_0_2213` (rel=0)
2. [ ] `langchain/libs/core/langchain_core/pydantic_v1/dataclasses.py_0_947` (rel=0)
3. [ ] `llama_index/llama-index-legacy/llama_index/legacy/langchain_helpers/__init__.py_0_237` (rel=0)
4. [ ] `langchain/libs/langchain/langchain/pydantic_v1/dataclasses.py_0_937` (rel=0)
5. [ ] `langchain/libs/core/langchain_core/pydantic_v1/main.py_0_933` (rel=0)

**Hybrid RRF:**
1. [ ] `langchain/docs/docs/integrations/vectorstores/weaviate.ipynb_28993_36303` (rel=0)
2. [ ] `langchain/cookbook/fireworks_rag.ipynb_5606_11528` (rel=0)
3. [ ] `langchain/libs/cli/langchain_cli/integration_template/integration_template/document_loaders.py_0_2213` (rel=0)
4. [ ] `langchain/docs/docs/integrations/vectorstores/weaviate.ipynb_21914_28992` (rel=0)
5. [ ] `langchain/libs/core/langchain_core/pydantic_v1/dataclasses.py_0_947` (rel=0)

---

### Example 4

**Query ID:** 76379440

**Query Text:**
```
How to see the Embedding of the documents with Chroma (or any other DB) saved in Lang Chain? I can see everything but the Embedding of the documents when I used Chroma with Langchain and OpenAI embeddings. It always show me None for that
Here is the code:
for db_collection_name in tqdm(["class1-sub2-chap3", "class2-sub3-chap4"]):
    documents = []
    doc_ids = []

    for doc_index in range(3):
        cl, sub, chap = db_collection_name.split("-")
        content = f"This is {db_collection_name}-doc{doc_index}"
        doc = Document(page_content=content, metadata={"chunk_num": doc_index, "chapter":chap, "class":cl, "subject":sub})
        documents.append(doc)
        doc_ids.append(str(doc_index))


    # # Initialize a Chroma instance with the original document
    db = Chroma.from_documents(
         collection_name=db_collection_name,
         documents=documents, ids=doc_ids,
         embedding=embeddings, 
         persist_directory="./data")
    
     db.persist()

when I do db.get(), I see everything as expected except embedding is None.
{'ids': ['0', '1', '2'],
 'embeddings': None,
 'documents': ['This is class1-sub2-chap3-doc0',
  'This is class1-sub2-chap3-doc1',
  'This is class1-sub2-chap3-doc2'],
 'metadatas': [{'chunk_num': 0,
   'chapter': 'chap3',
   'class': 'class1',
   'subject': 'sub2'},
  {'chunk_num': 1, 'chapter': 'chap3', 'class': 'class1', 'subject': 'sub2'},
  {'chunk_num': 2, 'chapter': 'chap3', 'class': 'class1', 'subject': 'sub2'}]}

My embeddings is also working fine as it returns:
len(embeddings.embed_documents(["EMBED THIS"])[0])
>> 1536

also, in my ./data directory I have Embedding file as chroma-embeddings.parquet

I tried the example with example given in document but it shows None too
# Import Document class
from langchain.docstore.document import Document

# Initial document content and id
initial_content = "This is an initial document content"
document_id = "doc1"

# Create an instance of Document with initial content and metadata
original_doc = Document(page_content=initial_content, metadata={"page": "0"})

# Initialize a Chroma instance with the original document
new_db = Chroma.from_documents(
    collection_name="test_collection",
    documents=[original_doc],
    embedding=OpenAIEmbeddings(),  # using the same embeddings as before
    ids=[document_id],
)

Here also new_db.get() gives me None

```

**Query Type:** `how_to`

**Failure Cause:** `LEX` – Lexical precision required

**Relevant Documents Retrieved (top-10):**
- BM25: 1
- Dense: 0
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_chroma.py_6632_14167` (rel=0)
2. [ ] `langchain/libs/partners/chroma/tests/integration_tests/test_vectorstores.py_7267_15685` (rel=0)
3. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_vdms.py_6843_12803` (rel=0)
4. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_4107_13535` (rel=0)
5. [ ] `langchain/libs/community/langchain_community/vectorstores/chroma.py_27622_34454` (rel=0)

**Dense:**
1. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_40612_42940` (rel=0)
2. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_chroma.py_6632_14167` (rel=0)
3. [ ] `langchain/libs/partners/chroma/tests/integration_tests/test_vectorstores.py_7267_15685` (rel=0)
4. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_4107_13535` (rel=0)
5. [ ] `langchain/libs/partners/chroma/tests/unit_tests/test_vectorstores.py_0_379` (rel=0)

**Hybrid RRF:**
1. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_chroma.py_6632_14167` (rel=0)
2. [ ] `langchain/libs/partners/chroma/tests/integration_tests/test_vectorstores.py_7267_15685` (rel=0)
3. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_4107_13535` (rel=0)
4. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_chroma.py_0_6629` (rel=0)
5. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_40612_42940` (rel=0)

---

### Example 5

**Query ID:** 76388280

**Query Text:**
```
How does LangChain help to overcome the limited context size of ChatGPT? It's not possible to pass long documents to ChatGPT directly due to its limited context size. So for example question answering or summarization of long documents is not possible at first sight. I've learned how ChatGPT can in principle "know" larger contexts -- basically by summarizing a sequence of previous contexts from the chat history -- but will this suffice to detect really long-range dependencies (bearing "meaning") inside really long texts?
LangChain seems to offer an solution, making use of OpenAI's API and  vectorstores. I'm looking for a high-level description what's going on when LangChain makes accessible long documents or even corpora of long documents to ChatGPT and then makes use of ChatGPT's NLP abilities by clever automated prompting, e.g. question answering or summarization. Let's assume that the documents are already formatted as LangChain Document objects.

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `ACR` – Acronym/symbol mismatch

**Relevant Documents Retrieved (top-10):**
- BM25: 1
- Dense: 0
- Hybrid: 2

**Top 5 Retrieved Documents:**

**BM25:**
1. [R] `langchain-nextjs-template/data/DefaultRetrievalText.ts_7898_16370` (rel=1)
2. [ ] `openai-cookbook/examples/data/oai_docs/prompt-engineering.txt_18190_27670` (rel=0)
3. [ ] `langchainjs/docs/core_docs/docs/tutorials/rag.ipynb_30095_38563` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/how_to/parent_document_retriever.mdx_0_4434` (rel=0)
5. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_19292_29815` (rel=0)

**Dense:**
1. [ ] `langchain/docs/docs/versions/migrating_memory/index.mdx_0_9772` (rel=0)
2. [ ] `langchain/libs/langchain/langchain/chains/conversational_retrieval/base.py_9181_18661` (rel=0)
3. [ ] `langchainjs/docs/core_docs/docs/versions/migrating_memory/index.mdx_0_11357` (rel=0)
4. [ ] `openai-cookbook/examples/vector_databases/pinecone/GPT4_Retrieval_Augmentation.ipynb_8282_17035` (rel=0)
5. [ ] `langchain/libs/langchain/langchain/memory/vectorstore_token_buffer_memory.py_0_7602` (rel=0)

**Hybrid RRF:**
1. [ ] `openai-cookbook/examples/vector_databases/pinecone/GPT4_Retrieval_Augmentation.ipynb_8282_17035` (rel=0)
2. [ ] `openai-cookbook/examples/data/oai_docs/prompt-engineering.txt_18190_27670` (rel=0)
3. [R] `langchain-nextjs-template/data/DefaultRetrievalText.ts_15_7898` (rel=1)
4. [ ] `langchain/libs/langchain/langchain/memory/prompt.py_0_8181` (rel=0)
5. [ ] `langchain/docs/docs/tutorials/summarization.ipynb_14440_21723` (rel=0)

---

### Example 6

**Query ID:** 76407803

**Query Text:**
```
define an output schema for a nested json in langchain Whats the recommended way to define an output schema for a nested json, the method I use doesn't feel ideal.
# adding to planner -> from langchain.experimental.plan_and_execute import load_chat_planner

refinement_response_schemas = [
        ResponseSchema(name="plan", description="""{'1': {'step': '','tools': [],'data_sources': [],'sub_steps_needed': bool},
 '2': {'step': '','tools': [<empty list>],'data_sources': [<>], 'sub_steps_needed': bool},}"""),] #define json schema in description, works but doesn't feel proper
    
refinement_output_parser = StructuredOutputParser.from_response_schemas(refinement_response_schemas)
refinement_format_instructions = refinement_output_parser.get_format_instructions()

refinement_output_parser.parse(output)

gives:
{'plan': {'1': {'step': 'Identify the top 5 strikers in La Liga',
   'tools': [],
   'data_sources': ['sports websites', 'official league statistics'],
   'sub_steps_needed': False},
  '2': {'step': 'Identify the top 5 strikers in the Premier League',
   'tools': [],
   'data_sources': ['sports websites', 'official league statistics'],
   'sub_steps_needed': False},
    ...
  '6': {'step': 'Given the above steps taken, please respond to the users original question',
   'tools': [],
   'data_sources': [],
   'sub_steps_needed': False}}}

it works but I want to know if theres a better way to go about this.

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `ACR` – Acronym/symbol mismatch

**Relevant Documents Retrieved (top-10):**
- BM25: 1
- Dense: 0
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_29817_38606` (rel=0)
2. [ ] `transformers/src/transformers/agents/prompts.py_10435_18430` (rel=0)
3. [ ] `langchainjs/langchain/src/agents/tests/structured_output_runnables.int.test.ts_0_5219` (rel=0)
4. [ ] `transformers/src/transformers/agents/prompts.py_25150_31408` (rel=0)
5. [ ] `transformers/src/transformers/agents/prompts.py_18432_25148` (rel=0)

**Dense:**
1. [ ] `langchain/libs/langchain/langchain/output_parsers/structured.py_0_3147` (rel=0)
2. [ ] `langchain/docs/docs/how_to/structured_output.ipynb_21155_27810` (rel=0)
3. [ ] `langchainjs/docs/core_docs/docs/how_to/debugging.mdx_117047_119951` (rel=0)
4. [ ] `langchain/libs/partners/fireworks/langchain_fireworks/chat_models.py_28252_28579` (rel=0)
5. [ ] `langchain/docs/docs/tutorials/extraction.ipynb_7174_13841` (rel=0)

**Hybrid RRF:**
1. [ ] `langchain/libs/langchain/langchain/output_parsers/structured.py_0_3147` (rel=0)
2. [ ] `transformers/src/transformers/agents/prompts.py_25150_31408` (rel=0)
3. [ ] `openai-cookbook/examples/Structured_Outputs_Intro.ipynb_0_7577` (rel=0)
4. [ ] `langchain/libs/langchain/langchain/agents/json_chat/base.py_0_7994` (rel=0)
5. [ ] `langchain/libs/langchain/langchain/chains/structured_output/base.py_8880_18860` (rel=0)

---

### Example 7

**Query ID:** 76451997

**Query Text:**
```
LangChain: Reduce size of tokens being passed to OpenAI I am using LangChain to create embeddings and then ask a question to those embeddings like so:
embeddings: OpenAIEmbeddings = OpenAIEmbeddings(disallowed_special=())
db = DeepLake(
    dataset_path=deeplake_url,
    read_only=True,
    embedding_function=embeddings,
)
retriever: VectorStoreRetriever = db.as_retriever()
model = ChatOpenAI(model_name="gpt-3.5-turbo") 
qa = ConversationalRetrievalChain.from_llm(model, retriever=retriever)
result = qa({"question": question, "chat_history": chat_history})

But I am getting the following error:
File "/xxxxx/openai/api_requestor.py", line 763, in _interpret_response_line
    raise self.handle_error_response(
openai.error.InvalidRequestError: This model's maximum context length is 4097 tokens. However, your messages resulted in 13918 tokens. Please reduce the length of the messages.

The chat_history is empty and the question is quite small.
How can I reduce the size of tokens being passed to OpenAI?
I'm assuming the response from the embeddings is too large being passed to openai. It might be easy enough to just figure out how to truncate the data being sent to openai.

```

**Query Type:** `how_to`

**Failure Cause:** `VER` – Version/numeric literal

**Relevant Documents Retrieved (top-10):**
- BM25: 1
- Dense: 0
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/cookbook/twitter-the-algorithm-analysis-deeplake.ipynb_267822_275529` (rel=0)
2. [ ] `openai-cookbook/examples/data/oai_docs/crawl-website-embeddings.txt_16996_22698` (rel=0)
3. [R] `langchain/libs/langchain/langchain/chains/conversational_retrieval/base.py_9181_18661` (rel=1)
4. [ ] `langchain-nextjs-template/data/DefaultRetrievalText.ts_7898_16370` (rel=0)
5. [ ] `openai-cookbook/examples/Question_answering_using_embeddings.ipynb_0_7611` (rel=0)

**Dense:**
1. [ ] `langchain/libs/partners/openai/langchain_openai/chat_models/base.py_0_8226` (rel=0)
2. [ ] `langchain/cookbook/twitter-the-algorithm-analysis-deeplake.ipynb_207880_214694` (rel=0)
3. [ ] `langchain/libs/community/langchain_community/llms/openai.py_36754_45321` (rel=0)
4. [ ] `llama_index/llama-index-packs/llama-index-packs-docugami-kg-rag/llama_index/packs/docugami_kg_rag/config/__init__.py_0_1578` (rel=0)
5. [ ] `langchain/libs/community/langchain_community/chat_models/anyscale.py_0_8275` (rel=0)

**Hybrid RRF:**
1. [ ] `openai-cookbook/examples/Embedding_long_inputs.ipynb_0_7701` (rel=0)
2. [ ] `langchain/libs/partners/openai/langchain_openai/embeddings/base.py_2848_11556` (rel=0)
3. [ ] `langchain/libs/community/langchain_community/chat_models/openai.py_5639_14465` (rel=0)
4. [ ] `azure-openai/Basic_Samples/Embeddings/dotnet/csharp/Embedding_long_inputs.ipynb_0_6096` (rel=0)
5. [ ] `langchainjs/examples/src/memory/summary_buffer.ts_0_3832` (rel=0)

---

### Example 8

**Query ID:** 76473726

**Query Text:**
```
How can I limit sourceDocs in langchain + pinecone response in JS? I'm using langchain with pinecode, it gives me 4 sourceDocs but I want only most relevant 1 sourceDoc.
I'm using javascript and don't know where to put top_k in code.
Here's my code
export const makeChain = (vectorStore) => {
  const model = new OpenAI({
    temperature: 0
    modelName: 'gpt-3.5-turbo', 
  });

  const chain = ConversationalRetrievalQAChain.fromLLM(
    model,
    vectorStore.asRetriever(),
    {
      qaTemplate: QA_PROMPT,
      questionGeneratorTemplate: CONDENSE_PROMPT,
      returnSourceDocuments: true,
    }
  );
  return chain;
};

/* create vectorStore*/
    const vectorStore = await PineconeStore.fromExistingIndex(
      new OpenAIEmbeddings({}),
      {
        pineconeIndex: index,
        textKey: 'text',
        namespace: PINECONE_NAME_SPACE, //namespace comes from your config folder
      }
    );

    //create chain
    const chain = makeChain(vectorStore);
    //Ask a question using chat history
    const response = await chain.call({
      question: sanitizedQuestion,
      chat_history: history || [],
    });
    ```
    


```

**Query Type:** `how_to`

**Failure Cause:** `VER` – Version/numeric literal

**Relevant Documents Retrieved (top-10):**
- BM25: 1
- Dense: 0
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchainjs/langchain/src/chains/tests/conversational_retrieval_chain.int.test.ts_0_7123` (rel=0)
2. [ ] `langchain-nextjs-template/data/DefaultRetrievalText.ts_15_7898` (rel=0)
3. [ ] `langchainjs/examples/src/chains/conversation_qa_custom_prompt_legacy.ts_0_2036` (rel=0)
4. [ ] `langchain-nextjs-template/data/DefaultRetrievalText.ts_7898_16370` (rel=0)
5. [ ] `langchainjs/docs/core_docs/docs/how_to/qa_per_user.ipynb_0_7644` (rel=0)

**Dense:**
1. [ ] `langchainjs/langchain/src/evaluation/qa/tests/eval_chain.int.test.ts_0_1300` (rel=0)
2. [ ] `langchainjs/libs/langchain-pinecone/package.json_0_3182` (rel=0)
3. [ ] `langchainjs/examples/src/indexes/vector_stores/pinecone/delete_docs.ts_0_1831` (rel=0)
4. [ ] `langchainjs/examples/src/memory/summary_llm.ts_0_2061` (rel=0)
5. [ ] `langchainjs/examples/src/prompts/semantic_similarity_example_selector_custom_retriever.ts_0_2757` (rel=0)

**Hybrid RRF:**
1. [ ] `langchainjs/examples/src/prompts/semantic_similarity_example_selector_custom_retriever.ts_0_2757` (rel=0)
2. [R] `langchainjs/examples/src/memory/vector_store.ts_0_4027` (rel=1)
3. [ ] `langchainjs/langchain/src/retrievers/tests/chain_extract.int.test.ts_0_1756` (rel=0)
4. [ ] `langchainjs/langchain/src/chains/tests/conversational_retrieval_chain.int.test.ts_0_7123` (rel=0)
5. [ ] `langchainjs/langchain/src/chains/tests/vector_db_qa_chain.int.test.ts_0_2669` (rel=0)

---

### Category Summary

**Failure Causes:**
- `ACR` Acronym/symbol mismatch: 77
- `AMB` Query ambiguity: 8
- `LEX` Lexical precision required: 19
- `VER` Version/numeric literal: 28

**Query Types:**
- `acronym_symbol`: 77
- `conceptual`: 4
- `how_to`: 41
- `version_numeric`: 10


## BM25 < Dense

Cases where Dense retrieves relevant documents but BM25 fails

**Total cases:** 62

### Example 1

**Query ID:** 76501723

**Query Text:**
```
issue parsing json file with Langchain Need some help.
I have the following json content in a file and would like to use langchain.js and gpt to parse , store and answer question such as
for example:
"find me jobs with 2 year experience" ==> should return a list
"I have knowledge in javascript find me jobs" ==> should return the jobs pbject
I use langchain json loader and I see the file is parse but it say that it find 13 docs . There is only be 3 docs in file . Is the json structure not correct?
Here is snippet of my parse code
const loader = new DirectoryLoader(docPath, {
  ".json": (path) => new JSONLoader(path),
});

const docs = await loader.load();
console.log(docs);
console.log(docs.length);

Here is my input data
[
  {
    "jobid":"job1",
    "title":"software engineer"
    "skills":"java,javascript",
    "description":"this job requires a associate degrees in CS and 2 years experience"
  },
   {
    "jobid":"job2",
    "skills":"math, accounting, spreadsheet",
    "description":"this job requires a degrees in accounting and 2 years experience"
  },
   {
    "jobid":"job3",
    "title":"programmer"
    "skills":"java,javascript,cloud computing",
    "description":"this job requires a ,master degrees in CS and 3 years experience"
  }
  
]

OUTPUT
[
  Document {
    pageContent: 'job1',
    metadata: {
      source: 'langchain-document-loaders-in-node-js/documents/jobs.json',
      line: 1
    }
  },
  Document {
    pageContent: 'software engineer',
    metadata: {
      source: 'langchain-document-loaders-in-node-js/documents/jobs.json',
      line: 2
    }
  },
  Document {
    pageContent: 'java,javascript',
    metadata: {
      source: 'langchain-document-loaders-in-node-js/documents/jobs.json',
      line: 3
    }
  },
  Document {
    pageContent: 'this job requires a associate degrees in CS and 2 years experience',
    metadata: {
      source: 'langchain-document-loaders-in-node-js/documents/jobs.json',
      line: 4
    }
  },
  Document {
    pageContent: 'job2',
    metadata: {
      source: 'langchain-document-loaders-in-node-js/documents/jobs.json',
      line: 5
    }
  },

...

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `AMB` – Query ambiguity

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchainjs/docs/core_docs/docs/integrations/document_loaders/file_loaders/directory.ipynb_0_5377` (rel=0)
2. [ ] `langchainjs/docs/core_docs/docs/how_to/document_loaders_json.mdx_0_2510` (rel=0)
3. [ ] `langchainjs/docs/core_docs/docs/integrations/document_loaders/file_loaders/csv.ipynb_0_6451` (rel=0)
4. [ ] `langchainjs/langchain/src/document_loaders/tests/json-blob.test.ts_0_2760` (rel=0)
5. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_19292_29815` (rel=0)

**Dense:**
1. [ ] `langchain/libs/langchain/langchain/output_parsers/json.py_0_340` (rel=0)
2. [ ] `TypeScript/src/testRunner/unittests/jsonParserRecovery.ts_0_1469` (rel=0)
3. [ ] `langchainjs/docs/core_docs/docs/how_to/document_loader_directory.mdx_0_1106` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/integrations/document_loaders/file_loaders/json.mdx_0_2115` (rel=0)
5. [ ] `langchainjs/langchain/src/output_parsers/json.ts_0_67` (rel=0)

**Hybrid RRF:**
1. [ ] `langchainjs/docs/core_docs/docs/integrations/document_loaders/file_loaders/json.mdx_0_2115` (rel=0)
2. [ ] `langchain/docs/docs/how_to/document_loader_json.mdx_0_8249` (rel=0)
3. [ ] `langchainjs/langchain/src/document_loaders/tests/json.test.ts_0_3256` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/how_to/document_loaders_json.mdx_0_2510` (rel=0)
5. [ ] `langchainjs/langchain/src/document_loaders/fs/text.ts_0_3851` (rel=0)

---

### Example 2

**Query ID:** 76080831

**Query Text:**
```
Do LOWER results from Chroma's similarity_with_score mean HIGHER Accuracy? I have a quick question: I'm using the Chroma vector store with LangChain.
And I brought up a simple docsearch with Chroma.from_texts.   I was initially very confused because i thought the similarity_score_with_score would be higher for queries that are close to answers, but it seems from my testing the opposite is true.   Is this becasue it's returning the 'distance' between the two vectors when it searches? I was looking at docs but it only says "List of Documents most similar to the query and score for each" but doesnt explain what 'score' is
Doc reference https://python.langchain.com/en/latest/reference/modules/vectorstores.html?highlight=similarity_search#langchain.vectorstores.Annoy.similarity_search_with_score Can also give more info on the (small to start) dataset im using and queries i tested with.

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `AMB` – Query ambiguity

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/docs/docs/concepts.mdx_79748_91568` (rel=0)
2. [ ] `langchain/docs/docs/integrations/vectorstores/chroma.ipynb_6484_13395` (rel=0)
3. [ ] `langchain/docs/docs/how_to/multi_vector.ipynb_0_7542` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_78125_90176` (rel=0)
5. [ ] `langchainjs/docs/core_docs/docs/integrations/vectorstores/couchbase.mdx_8775_16255` (rel=0)

**Dense:**
1. [R] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_22343_31938` (rel=1)
2. [ ] `langchain/libs/community/langchain_community/vectorstores/singlestoredb.py_25307_34187` (rel=0)
3. [ ] `langchain/libs/community/langchain_community/vectorstores/opensearch_vector_search.py_28220_37400` (rel=0)
4. [ ] `langchain/libs/community/langchain_community/vectorstores/jaguar.py_7239_14566` (rel=0)
5. [ ] `langchain/libs/partners/qdrant/langchain_qdrant/vectorstores.py_10780_20927` (rel=0)

**Hybrid RRF:**
1. [ ] `langchain/docs/docs/concepts.mdx_79748_91568` (rel=0)
2. [R] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_22343_31938` (rel=1)
3. [ ] `langchain/docs/docs/integrations/vectorstores/chroma.ipynb_6484_13395` (rel=0)
4. [ ] `langchain/libs/community/langchain_community/vectorstores/singlestoredb.py_25307_34187` (rel=0)
5. [ ] `langchain/docs/docs/how_to/multi_vector.ipynb_0_7542` (rel=0)

---

### Example 3

**Query ID:** 76265631

**Query Text:**
```
ChromaDb add single document, only if it doesn't exist I'm working with langchain and ChromaDb using python.
Now, I know how to use document loaders. For instance, the below loads a bunch of documents into ChromaDb:
from langchain.embeddings.openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings()

from langchain.vectorstores import Chroma
db = Chroma.from_documents(docs, embeddings, persist_directory='db')
db.persist()

But what if I wanted to add a single document at a time? More specifically, I want to check if a document exists before I add it. This is so I don't keep adding duplicates.
If a document does not exist, only then do I want to get embeddings and add it.
How do I do this using langchain? I think I mostly understand langchain but have no idea how to do seemingly basic tasks like this.

```

**Query Type:** `how_to`

**Failure Cause:** `AMB` – Query ambiguity

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/docs/docs/how_to/vectorstores.mdx_0_5549` (rel=0)
2. [ ] `langchain/docs/docs/integrations/vectorstores/chroma.ipynb_0_6483` (rel=0)
3. [ ] `langchain/cookbook/deeplake_semantic_search_over_chat.ipynb_0_6954` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/integrations/vectorstores/typesense.mdx_0_6195` (rel=0)
5. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_4107_13535` (rel=0)

**Dense:**
1. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_40612_42940` (rel=0)
2. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_0_4104` (rel=0)
3. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_4107_13535` (rel=0)
4. [ ] `langchain/libs/community/tests/integration_tests/vectorstores/test_chroma.py_6632_14167` (rel=0)
5. [R] `langchain/libs/partners/chroma/tests/integration_tests/test_vectorstores.py_7267_15685` (rel=1)

**Hybrid RRF:**
1. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_4107_13535` (rel=0)
2. [ ] `langchain/libs/community/langchain_community/vectorstores/chroma.py_0_9468` (rel=0)
3. [ ] `langchain/libs/langchain/langchain/retrievers/parent_document_retriever.py_0_5990` (rel=0)
4. [ ] `langchain/docs/docs/how_to/vectorstores.mdx_0_5549` (rel=0)
5. [ ] `langchain/libs/partners/chroma/langchain_chroma/vectorstores.py_40612_42940` (rel=0)

---

### Example 4

**Query ID:** 76364591

**Query Text:**
```
LangChain, terminating a chain on specific tool output Im using a conversational agent, with some tools, one of them is a calculator tool (for the sake of example).
Agent initializated as follows:
conversational_agent = initialize_agent(
        agent='chat-conversational-react-description',
        tools=[CalculatorTool()],
        llm=llm_gpt4,
        verbose=True,
        max_iterations=2,
        early_stopping_method="generate",
        memory=memory,
        # agent_kwargs=dict(output_parser=output_parser),
    )


When the CalculatorTool is being activated, it will return a string output, the agent takes that output and process it further to get to the "Final Answer" thus changing the formatting of the output from the CalculatorTool
For example, for input 10*10, the tool run() function will return 100, which will be propagated back to the agent, that will call self._take_next_step() and continue processing the output.
It will create a final output similar the result of your prompt of 10x10 is 100
I dont want the added formatting by the LLM, just the output of 100.
I want to break the chain when the CalculatorTool is done, and have it's output returned to the client as is.
I also have have tools that return serialized data, for a graph chart, having that data re-processed by next iterations of the agent will make it invalid.

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `AMB` – Query ambiguity

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/docs/docs/concepts.mdx_41904_51348` (rel=0)
2. [ ] `langchain-nextjs-template/data/DefaultRetrievalText.ts_7898_16370` (rel=0)
3. [ ] `openai-cookbook/examples/How_to_build_a_tool-using_agent_with_Langchain.ipynb_7698_15292` (rel=0)
4. [ ] `langchain/docs/docs/concepts.mdx_51350_60725` (rel=0)
5. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_47734_57246` (rel=0)

**Dense:**
1. [ ] `langchain/libs/langchain/langchain/agents/conversational/base.py_0_6237` (rel=0)
2. [ ] `llama_index/llama-index-core/llama_index/core/bridge/langchain.py_0_3972` (rel=0)
3. [ ] `langchain/libs/langchain/langchain/chains/llm.py_0_1256` (rel=0)
4. [ ] `langchain/libs/langchain/tests/unit_tests/agents/output_parsers/test_self_ask.py_0_1707` (rel=0)
5. [R] `langchain/templates/solo-performance-prompting-agent/solo_performance_prompting_agent/parser.py_0_818` (rel=1)

**Hybrid RRF:**
1. [ ] `langchain/libs/langchain/langchain/agents/conversational/base.py_0_6237` (rel=0)
2. [ ] `langchain/libs/langchain/langchain/evaluation/agents/trajectory_eval_chain.py_3317_12462` (rel=0)
3. [ ] `langchain/libs/langchain/langchain/agents/react/agent.py_0_5101` (rel=0)
4. [ ] `langchain/libs/langchain/langchain/agents/json_chat/base.py_0_7994` (rel=0)
5. [ ] `llama_index/llama-index-core/llama_index/core/agent/legacy/react/base.py_1401_10329` (rel=0)

---

### Example 5

**Query ID:** 76404464

**Query Text:**
```
Vector Stores storage in LangChain I am working with LangChain for the first time. Due to data security, I want to be sure about the storage of  langchain's vector store storage. I am using HNSWLib vector store, which mentions it is an in-memory store. What does it mean? Does Langchain/vector stores store any data in its servers?
https://js.langchain.com/docs/modules/indexes/vector_stores/integrations/hnswlib
https://github.com/nmslib/hnswlib

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `AMB` – Query ambiguity

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchainjs/docs/core_docs/docs/how_to/vectorstores.mdx_0_5289` (rel=0)
2. [ ] `langchainjs/docs/core_docs/docs/integrations/vectorstores/hnswlib.ipynb_0_6756` (rel=0)
3. [ ] `langchain/docs/docs/concepts.mdx_33170_41902` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/how_to/vectorstore_retriever.mdx_0_2415` (rel=0)
5. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_19292_29815` (rel=0)

**Dense:**
1. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_29817_38606` (rel=0)
2. [ ] `langchainjs/examples/src/indexes/vector_stores/hnswlib_delete.ts_0_384` (rel=0)
3. [ ] `langchain/libs/core/langchain_core/vectorstores/__init__.py_0_254` (rel=0)
4. [ ] `langchain/libs/langchain/langchain/vectorstores/base.py_0_125` (rel=0)
5. [R] `langchainjs/examples/src/indexes/vector_stores/hnswlib_saveload.ts_0_756` (rel=1)

**Hybrid RRF:**
1. [ ] `langchain/docs/docs/concepts.mdx_33170_41902` (rel=0)
2. [ ] `langchainjs/libs/langchain-community/src/vectorstores/closevector/common.ts_0_5759` (rel=0)
3. [ ] `langchainjs/docs/core_docs/docs/how_to/vectorstores.mdx_0_5289` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/concepts.mdx_29817_38606` (rel=0)
5. [ ] `langchainjs/docs/core_docs/docs/how_to/indexing.mdx_0_5748` (rel=0)

---

### Example 6

**Query ID:** 76546004

**Query Text:**
```
OpenAI Fine-tuning API: Why would I use LlamaIndex or LangChain instead of fine-tuning a model? I'm just getting started with working with LLMs, particularly OpenAIs and other OSS models. There are a lot of guides on using LlamaIndex to create a store of all your documents and then query on them. I tried it out with a few sample documents, but discovered that each query gets super expensive quickly. I think I used a 50-page PDF document, and a summarization query cost me around 1.5USD per query. I see there's a lot of tokens being sent across, so I'm assuming it's sending the entire document for every query. Given that someone might want to use thousands of millions of records, I can't see how something like LlamaIndex can really be that useful in a cost-effective manner.
On the other hand, I see OpenAI allows you to train a ChatGPT model. Wouldn't that, or using other custom trained LLMs, be much cheaper and more effective to query over your own data? Why would I ever want to set up LlamaIndex?

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `AMB` – Query ambiguity

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `openai-cookbook/examples/data/oai_docs/text-generation.txt_20613_28488` (rel=0)
2. [ ] `openai-cookbook/examples/data/example_pdfs/rag-deck.pdf_2245_11028` (rel=0)
3. [ ] `langchain/docs/docs/concepts.mdx_69796_79746` (rel=0)
4. [ ] `llama_index/docs/docs/examples/observability/OpenInferenceCallback.ipynb_69202_77992` (rel=0)
5. [ ] `openai-cookbook/examples/data/oai_docs/latency-optimization.txt_2826_10342` (rel=0)

**Dense:**
1. [R] `llama_index/docs/docs/module_guides/models/llms.md_0_6167` (rel=1)
2. [ ] `llama_index/docs/docs/understanding/putting_it_all_together/chatbots/building_a_chatbot.md_0_6607` (rel=0)
3. [ ] `llama_index/docs/docs/community/integrations/chatgpt_plugins.md_0_4634` (rel=0)
4. [ ] `llama_index/docs/docs/understanding/evaluating/cost_analysis/index.md_0_3782` (rel=0)
5. [ ] `llama_index/docs/docs/understanding/using_llms/privacy.md_0_936` (rel=0)

**Hybrid RRF:**
1. [ ] `llama_index/docs/docs/use_cases/q_and_a/index.md_0_4714` (rel=0)
2. [ ] `openai-cookbook/examples/data/oai_docs/text-generation.txt_20613_28488` (rel=0)
3. [R] `llama_index/docs/docs/module_guides/models/llms.md_0_6167` (rel=1)
4. [ ] `openai-cookbook/examples/data/example_pdfs/rag-deck.pdf_2245_11028` (rel=0)
5. [ ] `llama_index/docs/docs/understanding/putting_it_all_together/chatbots/building_a_chatbot.md_0_6607` (rel=0)

---

### Example 7

**Query ID:** 76633711

**Query Text:**
```
Langchain: text splitter behavior I don't understand the following behavior of Langchain recursive text splitter. Here is my code and output.
from langchain.text_splitter import RecursiveCharacterTextSplitter
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=10,
    chunk_overlap=0,
#     separators=["\n"]#, "\n", " ", ""]
)
test = """a\nbcefg\nhij\nk"""
print(len(test))
tmp = r_splitter.split_text(test)
print(tmp)

Output
13
['a\nbcefg', 'hij\nk']

As you can see, it outputs chunks of size 7 and 5 and only splits on one of the new line characters. I was expecting output to be ['a','bcefg','hij','k']

```

**Query Type:** `acronym_symbol`

**Failure Cause:** `SEM` – Over-general semantic match

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `langchain/libs/text-splitters/tests/unit_tests/test_text_splitters.py_8015_15553` (rel=0)
2. [ ] `langchain/docs/docs/how_to/split_by_token.ipynb_0_7093` (rel=0)
3. [ ] `langchain/libs/text-splitters/tests/unit_tests/test_text_splitters.py_37908_45469` (rel=0)
4. [ ] `langchainjs/docs/core_docs/docs/how_to/recursive_text_splitter.ipynb_0_6650` (rel=0)
5. [ ] `langchain/docs/docs/how_to/recursive_text_splitter.ipynb_0_6092` (rel=0)

**Dense:**
1. [ ] `langchain/libs/text-splitters/langchain_text_splitters/python.py_0_539` (rel=0)
2. [ ] `langchain/libs/text-splitters/langchain_text_splitters/nltk.py_0_1042` (rel=0)
3. [ ] `langchain/libs/text-splitters/README.md_0_1400` (rel=0)
4. [ ] `langchain/docs/docs/how_to/code_splitter.ipynb_0_6620` (rel=0)
5. [R] `langchain/libs/text-splitters/langchain_text_splitters/character.py_0_4762` (rel=1)

**Hybrid RRF:**
1. [ ] `langchain/libs/text-splitters/tests/unit_tests/test_text_splitters.py_0_8012` (rel=0)
2. [ ] `langchain/docs/docs/how_to/code_splitter.ipynb_0_6620` (rel=0)
3. [ ] `langchain/docs/docs/tutorials/rag.ipynb_14698_22145` (rel=0)
4. [ ] `llama_index/llama-index-core/tests/text_splitter/test_sentence_splitter.py_0_7425` (rel=0)
5. [ ] `llama_index/llama-index-legacy/tests/text_splitter/test_sentence_splitter.py_0_7429` (rel=0)

---

### Example 8

**Query ID:** 76645870

**Query Text:**
```
ImportError: cannot import name 'GPTSimpleVectorIndex' from 'llama_index' I am getting an ImportError while using GPTSimpleVectorIndex from the llama-index library. Have installed the latest version of llama-index library and trying to run it on python 3.9.
from llama_index import GPTSimpleVectorIndex, SimpleDirectoryReader, LLMPredictor, PromptHelper, ServiceContext
ImportError: cannot import name 'GPTSimpleVectorIndex' from 'llama_index' (E:\Experiments\OpenAI\data anaysis\llama-index-main\venv\lib\site-packages\llama_index\__init__.py

The source code is given below,
import os, streamlit as st

from llama_index import GPTVectorStoreIndex, SimpleDirectoryReader, LLMPredictor, PromptHelper, ServiceContext
from langchain.llms.openai import OpenAI


```

**Query Type:** `version_numeric`

**Failure Cause:** `SEM` – Over-general semantic match

**Relevant Documents Retrieved (top-10):**
- BM25: 0
- Dense: 1
- Hybrid: 0

**Top 5 Retrieved Documents:**

**BM25:**
1. [ ] `llama_index/llama-index-legacy/README.md_0_5643` (rel=0)
2. [ ] `llama_index/docs/docs/examples/property_graph/property_graph_custom_retriever.ipynb_0_6184` (rel=0)
3. [ ] `llama_index/README.md_3443_10101` (rel=0)
4. [ ] `llama_index/docs/docs/examples/property_graph/property_graph_neo4j.ipynb_0_6719` (rel=0)
5. [ ] `llama_index/docs/docs/examples/ingestion/async_ingestion_pipeline.ipynb_0_6464` (rel=0)

**Dense:**
1. [ ] `llama_index/docs/docs/getting_started/v0_10_0_migration.md_0_2359` (rel=0)
2. [ ] `llama_index/docs/docs/getting_started/installation.md_0_3063` (rel=0)
3. [ ] `llama_index/llama-index-legacy/llama_index/legacy/__init__.py_0_4474` (rel=0)
4. [ ] `llama_index/README.md_3443_10101` (rel=0)
5. [ ] `langchain/docs/docs/integrations/providers/llama_index.mdx_0_775` (rel=0)

**Hybrid RRF:**
1. [ ] `llama_index/README.md_3443_10101` (rel=0)
2. [ ] `llama_index/llama-index-legacy/llama_index/legacy/__init__.py_0_4474` (rel=0)
3. [ ] `llama_index/llama-index-legacy/README.md_0_5643` (rel=0)
4. [ ] `llama_index/docs/docs/getting_started/v0_10_0_migration.md_0_2359` (rel=0)
5. [ ] `llama_index/docs/docs/examples/property_graph/property_graph_custom_retriever.ipynb_0_6184` (rel=0)

---

### Category Summary

**Failure Causes:**
- `AMB` Query ambiguity: 48
- `SEM` Over-general semantic match: 14

**Query Types:**
- `acronym_symbol`: 38
- `conceptual`: 3
- `how_to`: 17
- `other`: 1
- `version_numeric`: 3


## Hybrid < Both

Cases where Hybrid RRF underperforms both BM25 and Dense

**Total cases:** 3

### Example 1

**Query ID:** 77828572

**Query Text:**
```
What is sent to the llm when using a chat model? I am confused by how multiple messages are combined and sent to a large language model such as ChatOpenAI.
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI bot. Your name is {name}."),
    ("human", "Hello, how are you doing?"),
    ("ai", "I'm doing well, thanks!"),
    ("human", "{user_input}"),
])

messages = template.format_messages(
    name="Bob",
    user_input="What is your name?"
)

messages

[SystemMessage(content='You are a helpful AI bot. Your name is Bob.'),
 HumanMessage(content='Hello, how are you doing?'),
 AIMessage(content="I'm doing well, thanks!"),
 HumanMessage(content='What is your name?')]

Is it generating text that looks like this:
System:
Human:
Assistant:
Human:
...

How can I print the final text sent to the llm?

```

**Query Type:** `conceptual`

**Failure Cause:** `FUS` – Fusion dilution

**Relevant Documents Retrieved (top-10):**
- BM25: 2
- Dense: 2
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [R] `langchain/libs/core/langchain_core/prompts/chat.py_27425_36259` (rel=1)
2. [ ] `langchain/libs/core/tests/unit_tests/prompts/test_chat.py_8851_17940` (rel=0)
3. [R] `langchain/libs/core/tests/unit_tests/prompts/test_chat.py_0_8848` (rel=1)
4. [ ] `langchainjs/langchain-core/src/prompts/tests/chat.mustache.test.ts_0_3909` (rel=0)
5. [ ] `langchain/docs/docs/tutorials/chatbot.ipynb_22093_29454` (rel=0)

**Dense:**
1. [ ] `langchain/libs/core/langchain_core/language_models/__init__.py_0_2702` (rel=0)
2. [ ] `langchain/libs/core/langchain_core/messages/system.py_0_2202` (rel=0)
3. [ ] `langchain/libs/community/langchain_community/chat_models/human.py_0_3723` (rel=0)
4. [ ] `langchain/libs/core/langchain_core/messages/human.py_0_2389` (rel=0)
5. [R] `llama_index/llama-index-core/llama_index/core/llms/chatml_utils.py_0_2010` (rel=1)

**Hybrid RRF:**
1. [R] `langchain/libs/core/langchain_core/prompts/chat.py_27425_36259` (rel=1)
2. [ ] `langchain/libs/core/tests/unit_tests/prompts/test_chat.py_8851_17940` (rel=0)
3. [ ] `langchain/libs/core/tests/unit_tests/prompts/__snapshots__/test_chat.ambr_52442_63226` (rel=0)
4. [ ] `transformers/docs/source/en/chat_templating.md_6991_13582` (rel=0)
5. [ ] `langchain/libs/core/tests/unit_tests/runnables/__snapshots__/test_runnable.ambr_285359_296103` (rel=0)

---

### Example 2

**Query ID:** 78591465

**Query Text:**
```
Unexpected string validation error in Langchain Pydantic output parser I do not understand why the below use of the PydanticOutputParser is erroring.
The docs do not seem correct - If I follow this exactly (i.e. use with_structured_output exclusively, without an output parser) then the output is a dict, not Pydantic class. So I thought I modified it consistently with so SO answers e.g. this
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.output_parsers import PydanticOutputParser

from uuid import uuid4
from pydantic import BaseModel, Field

class TestSummary(BaseModel):
    """Represents a summary of the concept"""

    id: str = Field(default_factory=lambda: str(uuid4()), description="Unique identifier")
    summary: str = Field(description="Succinct summary")
 
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0).with_structured_output(TestSummary)
parser = PydanticOutputParser(pydantic_object=TestSummary)
prompt = PromptTemplate(
    template="You are an AI summarizing long texts. TEXT: {stmt}",
    input_variables=["stmt"]
)
runnable = prompt | llm | parser 
result = runnable.invoke({"stmt": "This is a really long piece of literature I'm too lazy to read"})

The error is
ValidationError: 1 validation error for Generation
text
  str type expected (type=type_error.str)

As discussed, if I omit the output parser, I get a dict:
runnable = prompt | llm #| parser 
result = runnable.invoke({"stmt": "This is a really long piece of literature I'm too lazy to read"})
type(result)
dict


```

**Query Type:** `acronym_symbol`

**Failure Cause:** `FUS` – Fusion dilution

**Relevant Documents Retrieved (top-10):**
- BM25: 2
- Dense: 2
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [R] `langchain/docs/docs/how_to/output_parser_structured.ipynb_0_7046` (rel=1)
2. [ ] `langchain/libs/langchain/langchain/chains/structured_output/base.py_0_8875` (rel=0)
3. [ ] `langchain/libs/core/tests/unit_tests/output_parsers/test_pydantic_parser.py_0_6114` (rel=0)
4. [ ] `langchain/docs/docs/how_to/output_parser_json.ipynb_0_7316` (rel=0)
5. [ ] `langchain/docs/docs/how_to/structured_output.ipynb_21155_27810` (rel=0)

**Dense:**
1. [ ] `langchain/libs/core/tests/unit_tests/output_parsers/test_pydantic_parser.py_0_6114` (rel=0)
2. [ ] `langchain/libs/langchain/langchain/chains/openai_tools/extraction.py_0_3399` (rel=0)
3. [ ] `langchain/libs/community/langchain_community/chat_models/javelin_ai_gateway.py_0_7718` (rel=0)
4. [ ] `langchain/libs/langchain/langchain/agents/structured_chat/output_parser.py_0_3801` (rel=0)
5. [R] `langchain/libs/core/langchain_core/output_parsers/pydantic.py_0_4726` (rel=1)

**Hybrid RRF:**
1. [ ] `langchain/libs/core/tests/unit_tests/output_parsers/test_pydantic_parser.py_0_6114` (rel=0)
2. [ ] `langchain/libs/langchain/langchain/chains/openai_tools/extraction.py_0_3399` (rel=0)
3. [R] `langchain/libs/core/langchain_core/output_parsers/pydantic.py_0_4726` (rel=1)
4. [ ] `langchain/libs/langchain/langchain/chains/openai_functions/base.py_6254_10114` (rel=0)
5. [ ] `langchain/libs/langchain/langchain/chains/openai_functions/qa_with_structure.py_0_4841` (rel=0)

---

### Example 3

**Query ID:** 77571786

**Query Text:**
```
Using AuthGuard For Angular 17 routes I am following the docs of angular from Angular Guard
Below is my Guest Guard Code. The logic is to check if the user is available or not,
if available, redirect to dashboard else proceed to login page.
import { CanActivateFn } from '@angular/router';
import { Injectable } from '@angular/core';


@Injectable()

class PermissionsService {
  canActivate(): boolean {
    return false;
  }

}

export const guestGuard: CanActivateFn =  (route, state) => {
  return inject(PermissionsService).canActivate();
};

But this code throws error as
[ERROR] TS2304: Cannot find name 'inject'. [plugin angular-compiler]

src/app/guards/guest.guard.ts:15:13:
  15 │       return inject(PermissionsService).canActivate();


```

**Query Type:** `acronym_symbol`

**Failure Cause:** `FUS` – Fusion dilution

**Relevant Documents Retrieved (top-10):**
- BM25: 3
- Dense: 2
- Hybrid: 1

**Top 5 Retrieved Documents:**

**BM25:**
1. [R] `angular/adev/src/content/api-examples/router/route_functional_guards.ts_0_3607` (rel=1)
2. [ ] `angular/packages/examples/router/route_functional_guards.ts_0_3626` (rel=0)
3. [ ] `angular/packages/router/src/models.ts_24581_32904` (rel=0)
4. [R] `angular/adev/src/content/guide/di/dependency-injection-context.md_0_3004` (rel=1)
5. [R] `angular/packages/router/src/models.ts_0_8176` (rel=1)

**Dense:**
1. [R] `angular/adev/src/content/examples/router/src/app/auth/auth.guard.3.ts_0_358` (rel=1)
2. [ ] `angular/packages/router/src/models.ts_24581_32904` (rel=0)
3. [ ] `angular/packages/router/src/models.ts_32906_41002` (rel=0)
4. [ ] `angular/adev/src/content/examples/router/src/app/auth/auth-routing.module.ts_0_447` (rel=0)
5. [ ] `angular/adev/src/content/examples/router/src/app/app-routing.module.11.ts_0_1070` (rel=0)

**Hybrid RRF:**
1. [ ] `angular/packages/router/src/models.ts_24581_32904` (rel=0)
2. [R] `angular/adev/src/content/api-examples/router/route_functional_guards.ts_0_3607` (rel=1)
3. [ ] `angular/packages/router/src/models.ts_32906_41002` (rel=0)
4. [ ] `angular/packages/examples/router/route_functional_guards.ts_0_3626` (rel=0)
5. [ ] `angular/packages/router/src/models.ts_41004_48033` (rel=0)

---

### Category Summary

**Failure Causes:**
- `FUS` Fusion dilution: 3

**Query Types:**
- `acronym_symbol`: 2
- `conceptual`: 1


