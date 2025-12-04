import io
from PIL import Image
import matplotlib.pyplot as plt
import argparse
import sys
from dotenv import load_dotenv


def display_image_from_bytes(image_bytes):
    # Create a BytesIO object
    image_stream = io.BytesIO(image_bytes)

    # Open the image using PIL
    image = Image.open(image_stream)

    # Display the image using matplotlib
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    plt.axis('off')  # Hide the axes
    plt.show()


load_dotenv(override=True)

sys.path.append("..")
import textgrad as tg
from load_task import load_multimodal_instance_task


def config():
    parser = argparse.ArgumentParser(description="Optimize the Chameleon system for the ScienceQA task.")
    parser.add_argument("--task", type=str, default="scienceqa", help="The task to evaluate the model on.")
    parser.add_argument("--multimodal", action='store_true', help="Determine if we want to load multimodal dataset.")
    parser.add_argument("--task_instruction", type=str, default=None, help="The instruction for the task.")
    parser.add_argument("--evaluation_instruction", type=str, default=None, help="The instruction for the evaluation.")
    parser.add_argument("--instance_role", type=str, default=None, help="The role description of the instance.")
    parser.add_argument("--image_role", type=str, default=None, help="The role description of the image.")
    parser.add_argument("--question_role", type=str, default=None, help="The role description of the question.")
    parser.add_argument("--engine", type=str, default="gemini-2.5-flash", help="The API to use for inference.")
    # parser.add_argument("--engine", type=str, default="gpt-4o", help="The API to use for inference.")
    parser.add_argument("--eval_engine", type=str, default="gemini-2.5-flash", help="The API to use for evaluation.")
    # parser.add_argument("--eval_engine", type=str, default="gpt-4o", help="The API to use for evaluation.")
    parser.add_argument("--test_num", type=int, default=-1,
                        help="The number of test samples to evaluate., -1 means all.")

    # Parse known args first
    args, unknown = parser.parse_known_args()

    # If there are unknown arguments, print a warning
    if unknown:
        print(f"Warning: Unknown arguments {unknown}")

    return args


args = config()

llm_engine = tg.get_engine(engine_name=args.engine)  # gemini
# llm_engine = tg.get_engine(engine_name=args.engine, check_cache=False)
tg.set_backward_engine(llm_engine, override=True)

eval_engine = tg.get_engine(engine_name=args.eval_engine)  # gemini
# eval_engine = tg.get_engine(engine_name=args.eval_engine, check_cache=False)

# test_set = load_multimodal_instance_task(args.task,
#                                          evaluation_api=eval_engine,
#                                          task_instruction=args.task_instruction,  # NOTE: check the instruction
#                                          evaluation_instruction=args.evaluation_instruction,
#                                          # NOTE: check the instruction
#                                          )

test_set = [[1, 2, 3, {"pid": "pid"}, 5]]

total = min(args.test_num, len(test_set)) if args.test_num > 0 else len(test_set)

# image_bytes, query, answer, ques_data, *_ = test_set[46]
image_bytes, query, answer, ques_data, *_ = test_set[0]
pid = ques_data["pid"]

print(ques_data)
print(query)

# 转发以获取初始解决方案
from chameleon_modules import ChameleonAgent

agent = ChameleonAgent(args)
output = agent(pid=pid, example=ques_data, image_bytes=image_bytes)  # run the agent
output.generate_graph()

initial_solution = agent.state["solution"].value
print(f"# [Initial Solution]: {initial_solution}\n")
initial_prediction = output.value
print(f"# [Initial Prediction]: {initial_prediction}\n")

# TextGrad Optimization for the Example Question
from textgrad.loss import ImageQALoss, TextLoss
from textgrad import get_engine, Variable

evaluation_instruction = "Please analyze whether the generated solution is accurate and informative for answering the question. If it is not, provide feedback to refine the solution, ensuring it is relevant and helpful. The final solution should be concise and informative, providing a clear answer or explanation to help answer the question effectively."
response = Variable("What did the fish say when it hit the wall? Dam.", requires_grad=True)
loss_fn = TextLoss(eval_system_prompt=response, engine=args.eval_engine)

# evaluation_instruction = "Please analyze whether the generated solution is accurate and informative for answering the question. If it is not, provide feedback to refine the solution, ensuring it is relevant and helpful. The final solution should be concise and informative, providing a clear answer or explanation to help answer the question effectively."
# loss_fn = ImageQALoss(evaluation_instruction=evaluation_instruction, engine=args.eval_engine)

image_variable = tg.Variable(image_bytes, role_description="image to answer a question about", requires_grad=False)

#
query_role = "该任务涉及根据提供的上下文、元数据和知识生成问题的解决方案。提示要求提供一个解决方案，以帮助有效地回答问题，" + \
              "同时考虑问题内容和背景信息。解决方案可能包括与问题相关的步骤、解释或答案，有助于提高答案质量。"
query_role = "The task involves generating a solution to the question based on the context, metadata, and knowledge provided. The prompt asks to provide a solution that can help answer the question effectively, considering the question content, image, and background information. The solution may include steps, explanations, or answers related to the question, helping to enhance the answer quality."
query_variable = tg.Variable(query, role_description=query_role, requires_grad=False)

loss_fn_instance = lambda solution: loss_fn(question=query_variable, image=image_variable, response=solution)

final_prediction = agent.optimize(loss_fn_instance)

print("\nDone!")
print(agent.state)

# The Refined Solution from TextGrad
# final solution
final_solution = agent.state["optimized_solution"].value
print(f"==> [Final Solution]\n{final_solution}\n")

# final prediction
print(f"==> [Final Prediction]\n{final_prediction}\n")



if __name__ == '__main__':
    pass
