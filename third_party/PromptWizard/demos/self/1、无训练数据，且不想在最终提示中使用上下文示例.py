import sys
import os
import yaml
from promptwizard.glue.promptopt.instantiate import GluePromptOpt
from dotenv import load_dotenv

load_dotenv(override=True)

sys.path.insert(0, "../../")


def update_yaml_file(file_path, config_dict):
    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)
    for field, value in config_dict.items():
        data[field] = value
    with open(file_path, 'w') as file:
        yaml.dump(data, file, default_flow_style=False)
    print("YAML file updated successfully!")


path_to_config = "configs"
promptopt_config_path = os.path.join(path_to_config, "promptopt_config.yaml")
setup_config_path = os.path.join(path_to_config, "setup_config.yaml")

file_path = 'configs/promptopt_config.yaml'
config_dict = {
    "task_description": "You are a mathematics expert. You will be given a mathematics problem which you need to solve",
    "base_instruction": "Lets think step by step.",
    "mutation_rounds": 5
}
update_yaml_file(file_path, config_dict)

gp = GluePromptOpt(promptopt_config_path, setup_config_path, dataset_jsonl=None, data_processor=None)
best_prompt, expert_profile = gp.get_best_prompt(use_examples=False, run_without_train_examples=True,
                                                 generate_synthetic_examples=False)
print(1)
