import os
import openai
import dotenv

dotenv.load_dotenv()

llm_client = openai.OpenAI(
    # api_key="082847c1893e4ef2ad44bf7d2832d53e.KRmORAfUAOkZ0TRm",
    # base_url="https://open.bigmodel.cn/api/paas/v4",
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

if __name__ == '__main__':
    response = llm_client.chat.completions.create(
        model="glm-4.5-air",
        messages=[{"role": "user", "content": "你好，你是谁？"}],
        max_tokens=128,
        temperature=0.7,
        extra_body={
            "thinking": {"type": "disabled"}  # 禁用思考过程，让模型直接输出结果
        },
    )
    print(response)
