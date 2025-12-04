import os
from pydantic import BaseModel
import dotenv

dotenv.load_dotenv()

class PromptTextgradOPT(BaseModel):
    '''--------------------- 提示词优化参数 ---------------------'''
    # 需要优化的提示词
    system_prompt: str = os.getenv("SYSTEM_PROMPT", "Lets think step by step.")
    # 回答的格式
    answer_fromat_prompt: str = os.getenv("ANSWER_FROMAT_PROMPT", "")
    # 优化后提示词保存路径
    system_prompt_save_path: str = os.getenv("SYSTEM_PROMPT_SAVE_PATH", "")
    # 优化产生的中间提示词
    textgrad_history_prompt: str = os.getenv("TEXTGRAD_HISTORY_PROMPT", "")
    # 先验数据
    dir_path: str = os.getenv("DIR_PATH", "")
    # batch_size
    batch_size: int = int(os.getenv("BATCH_SIZE", 4))
    # 评估指令
    evaluation_instruction: str = os.getenv("EVALUATION_INSTRUCTION", "")