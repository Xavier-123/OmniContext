import os
import asyncio
import time

from OmniContext.config import omni_context_config
from OmniContext.log import logger


async def main():
    task_type = omni_context_config.task_type
    start_time = time.time()

    if task_type == "Classification":
        logger.info("------------- 分类任务 -------------")
        pass

    elif task_type == 'Extract':
        logger.info("------------- 经验提取 -------------")
        from OmniContext.prior_experience.train import TrainingFreeGRPO
        trainer = TrainingFreeGRPO(
            max_workers=omni_context_config.max_workers,
            temperature=omni_context_config.temperature
        )
        # 生成经验
        trainer.train(
            train_data_file=omni_context_config.train_data_file,
            experiences_file=omni_context_config.experiences_file,
            batch_size=omni_context_config.batch_size,
            epochs=omni_context_config.epochs,
            n=omni_context_config.n,
        )

    elif task_type == 'Optimization':
        logger.info("------------- 提示词优化 -------------")
        from promptwizard.glue.promptopt.instantiate import GluePromptOpt
        from OmniContext.prompt_opt.prompt_wizard_opt.prompt_wizard_opt import gsm8k_processor, update_yaml_file
        if omni_context_config.optimization_method == "promptwizard":

            # 更新参数
            file_path = f'{omni_context_config.path_to_config}/promptopt_config.yaml'
            config_dict = {
                "task_description": omni_context_config.task_description,
                "base_instruction": omni_context_config.base_instruction,
                "answer_format": omni_context_config.answer_format,
            }
            update_yaml_file(file_path, config_dict)

            promptopt_config_path = os.path.join(omni_context_config.path_to_config, "promptopt_config.yaml")
            setup_config_path = os.path.join(omni_context_config.path_to_config, "setup_config.yaml")
            gp = GluePromptOpt(promptopt_config_path, setup_config_path,
                               dataset_jsonl=omni_context_config.dataset_jsonl,
                               data_processor=gsm8k_processor)
            best_prompt, expert_profile = gp.get_best_prompt(use_examples=True, run_without_train_examples=False,
                                                             generate_synthetic_examples=False)
            print(f"best_prompt: {best_prompt}")
            print("-" * 50)

            end_time = time.time()
            logger.info(f"提示词优化时间：{start_time - end_time}")

            # 保存提示词
            with open(f"./data/prompt_opt/prompt_wizard_opt/lantu_best_prompt.txt", "w", encoding="utf-8") as f:
                f.write(best_prompt)
            with open(f"./data/prompt_opt/prompt_wizard_opt/lantu_expert_profile.txt", "w", encoding="utf-8") as f:
                f.write(expert_profile)

            logger.info("extract END!!!!!!!!!!")

        elif omni_context_config.optimization_method == "textgrad":
            from OmniContext.prompt_opt.prompt_textgrad_opt.prompt_textgrad_opt import TextGradsClassificationComponent

            # system_prompt = "你是一个意图识别专家，分析通话记录，判断客户是否拒绝试驾邀约。"
            textgrad_object = TextGradsClassificationComponent(
                model_name=omni_context_config.MODEL_NAME,
                system_prompt=omni_context_config.system_prompt,
                answer_fromat_prompt=omni_context_config.answer_fromat_prompt,
                system_prompt_save_path=omni_context_config.system_prompt_save_path,
                textgrad_history_prompt=omni_context_config.textgrad_history_prompt,
                dir_path=omni_context_config.dir_path,
                evaluation_instruction="",
            )
            print(f"System Prompt: {omni_context_config.system_prompt}")
            system_prompt = textgrad_object.train()
            print(f"Optimized System Prompt: {system_prompt}")


if __name__ == '__main__':
    asyncio.run(main())
