from pydantic import BaseModel


class RAG(BaseModel):
    '''--------------------- 知识库参数 ---------------------'''
    pass


import re
import os
import sqlite3
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import Tool
# from langchain_core.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
# from langchain_core.documents.base import Document
from langchain_classic.chains.llm import LLMChain
from langchain_classic.agents import initialize_agent, AgentType
from langchain_chroma.vectorstores import Chroma

# --------------------------
# 1. 初始化 Embeddings + Chroma
# 康田紫悦府
# --------------------------
embedding = OpenAIEmbeddings(
    model="Qwen/Qwen3-Embedding-8B",
    openai_api_key="ms-c429b084-79ba-4a00-a749-aae8681e902d",
    openai_api_base="https://api-inference.modelscope.cn/v1",
)
# embed_query = embedding.embed_query("nihao")
# print(embed_query)
# embed_documents = embedding.embed_documents(["nihao", "query"])
# print(embed_documents)

vector_store = Chroma(
    collection_name="docs",
    embedding_function=embedding,
    persist_directory="./chroma_store"
)


def vector_search(query, k=5):
    """向量检索"""
    docs = vector_store.similarity_search(query, k=k)
    return "\n".join([d.page_content for d in docs])


vector_search_tool = Tool(
    name="VectorSearch",
    func=vector_search,
    description="基于向量召回语义相似内容，输入文本 Query 得到相关文档"
)


# --------------------------
# 2. 关键词匹配
# --------------------------
def keyword_match(query):
    """简单关键词搜索"""
    words = re.findall(r"\w+", query)
    matched_docs = []

    collection = vector_store._collection.get(include=["documents"])  # 直接取 raw 文档
    docs = collection["documents"]

    for d in docs:
        if any(w.lower() in d.lower() for w in words):
            matched_docs.append(d)

    return "\n".join(matched_docs[:5]) if matched_docs else "无匹配结果"


keyword_tool = Tool(
    name="KeywordMatch",
    func=keyword_match,
    description="执行关键词匹配，输入用户 query 返回包含关键词的文档"
)

# --------------------------
# 3. LLM 结果重排序
# --------------------------
rerank_prompt = PromptTemplate(
    input_variables=["query", "candidates"],
    template="""
你是一个智能排序模型，请根据 Query 对候选内容进行重排序，只保留最相关的 3 条。

Query: {query}

Candidates:
{candidates}

请输出重排后的结果（纯文本）。
"""
)

llm = ChatOpenAI(
    model="Qwen/Qwen3-Reranker-8B",
    api_key="ms-c429b084-79ba-4a00-a749-aae8681e902d",
    api_base="https://api-inference.modelscope.cn/v1",
)

rerank_chain = LLMChain(
    llm=llm,
    prompt=rerank_prompt
)


def rerank(query_and_candidates: str):
    """输入 'query\n---\ncandidates' 格式"""
    query, candidates = query_and_candidates.split("###")
    return rerank_chain.run({
        "query": query.strip(),
        "candidates": candidates.strip()
    })


rerank_tool = Tool(
    name="Rerank",
    func=rerank,
    description="输入格式: query + '###' + candidates，用于重排序候选内容"
)

# --------------------------
# 4. SQLite 增删改查
# --------------------------
DB_PATH = "db.sqlite3"


def execute_sql(sql: str):
    """执行 SQL 并返回结果"""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    try:
        cur.execute(sql)
        result = cur.fetchall()
        conn.commit()
    except Exception as e:
        result = str(e)
    conn.close()
    return str(result)


sql_tool = Tool(
    name="SQLite",
    func=execute_sql,
    description="执行任意 SQLite SQL 语句，如 SELECT/INSERT/UPDATE/DELETE"
)

# --------------------------
# 5. 初始化 Agent
# --------------------------
tools = [vector_search_tool, keyword_tool, rerank_tool, sql_tool]

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.OPENAI_FUNCTIONS,
    verbose=True
)

# --------------------------
# 6. 示例调用
# --------------------------
if __name__ == "__main__":
    print(agent.run("帮我查询数据库里所有的用户"))
    print(agent.run("帮我检索一下关于 5G 网络优化 的相关内容，并进行重排序"))
