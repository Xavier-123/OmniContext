import os
from pydantic import BaseModel
import dotenv

dotenv.load_dotenv()


class PromptWizardOPT(BaseModel):
    '''--------------------- 提示词优化参数 ---------------------'''
    optimization_method: str = os.getenv("OPTIMIZATION_METHOD", default="promptwizard")
    # 对当前任务的描述，该描述将输入到提示中
    task_description: str = os.getenv("TASK_DESCRIPTION",
                                      default="You are a mathematics expert. You will be given a mathematics problem which you need to solve")
    # 指定答案格式的说明
    answer_format: str = os.getenv("ANSWER_FORMAT",
                                   default="For each question present the reasoning followed by the correct answer.仅在<ANS_START>和<ANS_END>标签之间包装您的最终答案。")
    # 根据数据集的基本指令
    base_instruction: str = os.getenv("BASE_INSTRUCTION", default="")
    # 提示中所需的上下文示例数量
    few_shot_count: int = int(os.getenv("FEW_SHOT_COUNT", default=2))
    generate_expert_identity: bool = True if os.getenv("GENERATE_EXPERT_IDENTITY",
                                                       default="True").lower() == "true" else False
    generate_intent_keywords: bool = False if os.getenv("GENERATE_INTENT_KEYWORDS",
                                                        default="False").lower() == "false" else True
    # 是否需要为上下文示例生成推理理由
    generate_reasoning: bool = True if os.getenv("GENERATE_REASONING", default="True").lower() == "true" else False
    # 评估提示信息的最大小批次数量
    max_eval_batches: int = int(os.getenv("MAX_EVAL_BATCHES", default=6))
    # 只有正确回答的问题批次数量最少，才能认为一个提示有效。
    min_correct_count: int = int(os.getenv("MIN_CORRECT_COUNT", default=1))
    # 对任务描述进行变异并随后细化指令所需的迭代次数
    mutate_refine_iterations: int = int(os.getenv("MUTATE_REFINE_ITERATIONS", default=3))
    # 生成不同样式时要执行的变异轮数
    mutation_rounds: int = int(os.getenv("MUTATION_ROUNDS", default=1))
    num_train_examples: int = int(os.getenv("NUM_TRAIN_EXAMPLES", default=1))
    prompt_technique_name: str = os.getenv("PROMPT_TECHNIQUE_NAME", default="critique_n_refine")
    # 在训练阶段，单次训练中向LLM提出的问题数量
    questions_batch_size: int = int(os.getenv("QUESTIONS_BATCH_SIZE", default=2))
    refine_instruction: bool = True if os.getenv("GENERATE_REASONING", default="True").lower() == "true" else False
    # 用于完善任务描述和上下文示例的迭代次数
    refine_task_eg_iterations: int = int(os.getenv("REFINE_TASK_EG_ITERATIONS", default=3))
    # 用于训练的训练集样本数量
    seen_set_size: int = int(os.getenv("SEEN_SET_SIZE", default=3))
    # 提示突变中使用的思维风格变体数量
    style_variation: int = int(os.getenv("STYLE_VARIATION", default=3))
    # 从评分阶段中选出的最佳提示数量，将纳入下一阶段的考虑范围
    top_n: int = int(os.getenv("TOP_N", default=1))
    unique_model_id: str = os.getenv("UNIQUE_MODEL_ID", default="gpt-4o")
    dataset_jsonl: str = os.getenv("DATASET_JSONL", default="train.jsonl")
    path_to_config: str = os.getenv("PATH_TO_CONFIG", default="OmniContext/prompt_opt/prompt_wizard_opt/configs")