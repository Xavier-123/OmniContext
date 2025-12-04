import os
import dotenv
from typing import Optional, Literal

from .prior_experience import PriorExperience
from .prompt_opt.prompt_textgrad_opt import PromptTextgradOPT
from .prompt_opt.prompt_wizard_opt import PromptWizardOPT

dotenv.load_dotenv()


class OmniContextConfig(PriorExperience, PromptTextgradOPT, PromptWizardOPT):
    # --------------------- 通用 ---------------------
    # max_context_length: int = 4096
    #
    task_type: Literal['Classification', 'Extract', 'Optimization'] = os.getenv("TASK_TYPE", default="Classification")
    model_name: str = os.getenv("MODEL_NAME")
    api_key: str = os.getenv("API_KEY")
    base_url: str = os.getenv("BASE_URL")
    # temperature: float = float(os.getenv("TEMPERATURE", default=0.7))

    # --------------------- 提取先验经验参数 ---------------------

    # --------------------- 提示词优化参数 ---------------------

    # --------------------- 知识库参数 ---------------------

    # --------------------- 推理测试参数 ---------------------


omni_context_config = OmniContextConfig()

if __name__ == '__main__':
    obj = OmniContextConfig()
    print(obj)
    print(1)
