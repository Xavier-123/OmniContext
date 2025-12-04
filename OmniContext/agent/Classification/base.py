import os
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from langgraph.prebuilt import create_react_agent
from langgraph.graph import END
from langgraph.graph import StateGraph, START

from typing import TypedDict

from OmniContext.log import logger

class ClassificationState(TypedDict):
    query: str
    label: str
    predict: str


async def init_node(state: ClassificationState):
    print(f"------------ init_node ------------")
    # 初始化
    logger.info(f"state: {state}")

    return {
        "predict": "",
    }

async def retrieval_node(state: ClassificationState):
    print(f"------------ retrieval_node ------------")
    # 检索模块
    return

async def extract_node(state: ClassificationState):
    print(f"------------ extract_node ------------")
    # 提取结构化关键信息，并持久化
    return


async def end_state(state: ClassificationState):
    print(f"------------ end_node ------------")
    return



workflow = StateGraph(ClassificationState)
# app = workflow.compile()


if __name__ == '__main__':
    app = workflow.compile()