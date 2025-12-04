import os
import re
import textgrad as tg
from abc import ABC, abstractmethod
import pandas as pd
# import thrid_package.textgrad.textgrad as tg

from OmniContext.log import logger
from OmniContext.config import omni_context_config as config


def parse_json_str(json_str: str):
    import json
    json_str = json_str.replace("```json", "").replace("```", "")
    json_obj = json.loads(json_str)
    return json_obj


def create_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def parse_integer_answer(answer: str, only_first_line: bool = False):
    try:
        if only_first_line:
            answer = answer.strip().split('\n')[0]
        answer = answer.strip()
        # find the last token that has a number in it
        answer = [token for token in answer.split() if any(c.isdigit() for c in token)][-1]
        answer = answer.split('.')[0]
        answer = ''.join([c for c in answer if c.isdigit()])
        answer = int(answer)

    except (ValueError, IndexError):
        # print(answer)
        answer = 0

    return answer


# def string_based_equality_fn(prediction: tg.Variable, ground_truth_answer: tg.Variable):
#     # 用来计算loss
#     return int(parse_integer_answer(str(prediction.value)) == int(parse_integer_answer(str(ground_truth_answer.value))))


def string_based_equality_fn(prediction: tg.Variable, ground_truth_answer: tg.Variable):
    # 定制损失函数
    # label = []
    if str(prediction.value) == str(ground_truth_answer.value):
        return 1
    elif str(prediction.value) == "yes" and str(ground_truth_answer.value) == "no":
        return 0
    elif str(prediction.value) == "no" and str(ground_truth_answer.value) == "yes":
        return 0.5


class Dataset(ABC):
    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def __getitem__(self):
        pass

    @abstractmethod
    def __len__(self):
        pass


class TextGradDataset(Dataset):
    def __init__(self, data_path: str = None, split: str = "train", *args, **kwargs):
        """
        The train, val, test splits were constructed from  50/100/100 examples.

        Args:
            data_path (string): Root directory of the dataset
            split (string, optional): The dataset split, supports ``"train"`` (default), ``"val"`` and ``"test"``.
        """
        if data_path is None:
            raise "data path is none"
        self.split = split
        assert split in ["train", "val", "test"]
        data_path = os.path.join(data_path, f"{split}.csv")
        self.data = pd.read_csv(data_path, index_col=0)
        self._task_description = "You will answer a reasoning question. Think step by step. The last line of your response should be of the following format: 'Answer: $VALUE' where VALUE is a numerical value."

    def get_task_description(self):
        return self._task_description

    def __getitem__(self, index):
        row = self.data.iloc[index]
        return row["x"], row["y"]

    def __len__(self):
        return len(self.data)


class TextGradsMathComponent:
    def __init__(self):
        pass


class TextGradsClassificationComponent:
    def __init__(self,
                 model_name,
                 system_prompt,
                 answer_fromat_prompt,
                 system_prompt_save_path,
                 textgrad_history_prompt,
                 dir_path,
                 batch_size=4,
                 evaluation_instruction="",
                 answer_start_tag="<ANS_START>",
                 answer_end_tag="<ANS_END>",
                 ):
        super().__init__()
        self.model_name = model_name
        self._load_engine()
        self.dir_path = dir_path
        self._load_data()
        self.batch_size = batch_size
        self.system_prompt_save_path = system_prompt_save_path
        self.textgrad_history_prompt = textgrad_history_prompt

        self.evaluation_instruction = evaluation_instruction if evaluation_instruction != "" else "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
        self.eval_instruction = tg.Variable(self.evaluation_instruction, requires_grad=False,
                                            role_description="evaluation instruction for the task")

        # 需要优化的提示词
        self.system_prompt = tg.Variable(system_prompt, requires_grad=True,
                                         role_description="system prompt to guide the LLM's reasoning strategy for accurate responses")
        self.output_fromat_prompt = answer_fromat_prompt

        # 构建推理模型
        self.model = tg.BlackboxLLM(self.llm_engine, system_prompt=system_prompt)
        # 优化器
        self.optimizer = tg.TGD(parameters=list(self.model.parameters()))

        self.train_set = TextGradDataset(data_path=self.dir_path, split="train")
        self.val_set = TextGradDataset(data_path=self.dir_path, split="val")
        self.test_set = TextGradDataset(data_path=self.dir_path, split="test")

    def _load_engine(self):
        logger.info(f"model name: {self.model_name}")
        self.llm_engine = tg.get_engine(self.model_name)
        tg.set_backward_engine(self.llm_engine, override=True)

    def _load_data(self):
        # 获取数据
        from textgrad.loss import MultiFieldTokenParsedEvaluation
        # from third_party.textgrad.textgrad.loss import MultiFieldTokenParsedEvaluation

        try:
            from textgrad.autograd.string_based_ops import StringBasedFunction
            fn_purpose = "The runtime of string-based function that checks if the prediction is correct."
            self.eval_fn = StringBasedFunction(string_based_equality_fn, function_purpose=fn_purpose)
        except Exception as e:
            role_descriptions = [
                "Question for the task",
                "Ground truth answer",
                "Reasoning and prediction from the language model"
            ]
            evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
            eval_instruction = tg.Variable(evaluation_instruction, requires_grad=False,
                                           role_description="evaluation instruction for the task")
            self.eval_fn = MultiFieldTokenParsedEvaluation(
                eval_instruction,
                engine=self.llm_engine,
                role_descriptions=role_descriptions,
                parse_tags=["<ACCURACY>", "</ACCURACY>"]
            )

    def _val(self):
        # 验证
        correct = 0
        for idx, values in enumerate(self.val_set):
            question_str, answer_str = values

            # 验证提示词准确率
            prediction_value = self.infer(question_str)
            if prediction_value['refuse'] == answer_str:
                correct += 1

        logger.info(f"验证集正确率：{correct / len(self.val_set) * 100:.2f}%")

        # 保存提示词
        create_dir(os.path.dirname(self.textgrad_history_prompt))
        with open(self.textgrad_history_prompt, "a", encoding="utf-8") as f:
            f.write(f"验证集正确率：{correct / len(self.val_set) * 100:.2f}%\n")
            f.write(self.model.system_prompt.value + "\n")

    def step_train(self, optimizer, system_prompt, output_fromat_prompt, idx, values):
        # 优化一步
        try:
            question_strs, answer_strs = values
            logger.info("-" * 30 + str(idx) + "-" * 30)

            # 开始训练
            loss_batch = []
            for question_str, answer_str in zip(question_strs, answer_strs):
                retry_count = 3  # 重试次数
                question = tg.Variable(question_str + output_fromat_prompt, role_description="question to the LLM",
                                       requires_grad=False)
                answer = tg.Variable(answer_str, role_description="answer to the question", requires_grad=False)

                while retry_count:
                    logger.info(f"retry count: {4 - retry_count}")
                    prediction_old = self.model(question)

                    # 解析结果
                    try:
                        ANSWER_START = "<ANS_START>"
                        ANSWER_END = "<ANS_END>"
                        ANSWER_DELIMITER_PATTERN = r"(?s)(?<=" + ANSWER_START + ")(.*?)(?=" + ANSWER_END + ")"
                        answer_matches = re.findall(ANSWER_DELIMITER_PATTERN, prediction_old.value)
                        prediction_value = answer_matches[0]
                        logger.info(f"prediction: {prediction_value}, label: {answer_str}")
                        prediction_value = tg.Variable(prediction_value,
                                                       role_description="response from the language model",
                                                       requires_grad=False)
                        break

                    except Exception as e:
                        logger.info(f"json解析报错: {e}\n  prediction: {prediction_old.value}, label: {answer_str}")
                        continue

                # 计算loss
                loss = self.eval_fn(inputs=dict(prediction=prediction_value, ground_truth_answer=answer))
                loss_batch.append(loss)

            try:
                total_loss = tg.sum(loss_batch)
                logger.info(f"Backward step")
                total_loss.backward()
                logger.info(f"Optimizer step")
                optimizer.step()
            except Exception as e:
                self.logger.error(
                    f"[Backward/Optimize error] Backward/Optimizer step error: {e}; Cause: {getattr(e, '__cause__', None)}")

            # 最新预测
            prediction_new = self.model(question)
            try:
                ANSWER_START = "<ANS_START>"
                ANSWER_END = "<ANS_END>"
                ANSWER_DELIMITER_PATTERN = r"(?s)(?<=" + ANSWER_START + ")(.*?)(?=" + ANSWER_END + ")"
                answer_matches = re.findall(ANSWER_DELIMITER_PATTERN, prediction_old.value)
                prediction_new_value = answer_matches[0]
                logger.info(f"new prediction: {prediction_new_value}, label: {answer_str}")
            except Exception as e:
                logger.info(
                    f"json解析报错: {e}\n  new prediction: {prediction_new.value}, label: {answer_str}")

        except Exception as e:
            logger.error(e)

        self.system_prompt = self.model.system_prompt
        return optimizer, system_prompt, prediction_new

    def train(self):
        try:
            train_loader = tg.tasks.DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)
            for idx, values in enumerate(train_loader):
                # 训练
                self.optimizer, self.system_prompt, prediction_new = self.step_train(self.optimizer,
                                                                                     self.system_prompt,
                                                                                     self.output_fromat_prompt,
                                                                                     idx,
                                                                                     values)
                # 验证优化结果
                if (idx + 1) % 4 == 0:
                    self._val()

        except Exception as e:
            logger.info(e)
        finally:
            # 保存 system_prompt
            create_dir(os.path.dirname(self.system_prompt_save_path))
            with open(self.system_prompt_save_path, "w") as f:
                f.write(self.model.system_prompt.value)

        logger.info(f"Optimized system prompt: {self.model.system_prompt.value}")
        return self.model.system_prompt.value


if __name__ == '__main__':
    system_prompt = "你是一个意图识别专家，分析通话记录，判断客户是否拒绝试驾邀约。"

    textgrad_object = TextGradsClassificationComponent(
        model_name=config.model_name,
        system_prompt=system_prompt,
        answer_fromat_prompt='yes表示拒绝和无意向试驾，no表示其它情况，仅在<ANS_START>和<ANS_END>标签之间包装您的最终答案。',
        system_prompt_save_path="../../../data/prompt_opt/prompt_textgrad_opt/system_prompt.txt",
        textgrad_history_prompt="../../../data/prompt_opt/prompt_textgrad_opt/history_prompt.txt",
        dir_path="../../../data/prompt_opt/prompt_textgrad_opt/",
        batch_size=1,
        evaluation_instruction="",
    )
    print(f"system_prompt: {system_prompt}")
    system_prompt = textgrad_object.train()
    print(f"Optimized system prompt: {system_prompt}")
