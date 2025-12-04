import textgrad as tg


def minimum_instance_optimization_example():
    initial_solution = """To solve the equation 3x^2 - 7x + 2 = 0, we use the quadratic formula:
    x = (-b ± √(b^2 - 4ac)) / 2a
    a = 3, b = -7, c = 2
    x = (7 ± √((-7)^2 - 4 * 3(2))) / 6
    x = (7 ± √(7^3) / 6
    The solutions are:
    x1 = (7 + √73)
    x2 = (7 - √73)"""

    # Define the variable to optimize, let requires_grad=True to enable gradient computation
    solution = tg.Variable(initial_solution,
                           requires_grad=True,
                           role_description="数学问题的解")

    # Define the optimizer, let the optimizer know which variables to optimize, and run the loss function

    loss_fn = tg.TextLoss("你将评估一道数学题的答案。不要试图自己解决，不要给出解决方案，只识别错误。要超级简洁。")

    optimizer = tg.TGD(parameters=[solution])
    loss = loss_fn(solution)
    print(f"loss: {loss}")
    print("-" * 10)

    loss.backward()
    optimizer.step()
    print(f"solution: {solution.value}")


def minimum_hint_optimization_example():
    import textgrad as tg
    from textgrad.tasks import load_task

    # llm_engine = tg.get_engine("gpt-3.5-turbo")
    # tg.set_backward_engine("gpt-4o")

    # llm_engine = tg.get_engine("gemini-2.5-flash")
    # tg.set_backward_engine("gemini-2.5-flash", override=True)

    llm_engine = tg.get_engine("glm-4.5-air")
    tg.set_backward_engine("glm-4.5-air", override=True)
    print(llm_engine.generate("你是谁？"))

    eval_fn = None

    _, val_set, _, eval_fn = load_task("BBH_object_counting", llm_engine)

    evaluation_instruction = "Below is a question from a question-answering task, the ground truth answer, and reasoning with the final prediction. Is the final prediction correct, i.e. the same as the ground truth answer? Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
    eval_instruction = tg.Variable(evaluation_instruction, requires_grad=False,
                                   role_description="evaluation instruction for the task")
    role_descriptions = [
        "Question for the task",
        "Ground truth answer",
        "Reasoning and prediction from the language model"
    ]

    if eval_fn == None:
        eval_fn = tg.loss.MultiFieldTokenParsedEvaluation(
            eval_instruction,
            engine=llm_engine,
            role_descriptions=role_descriptions,
            parse_tags=["<ACCURACY>", "</ACCURACY>"]
        )

    system_prompt = tg.Variable(
        "你是一个汽车销售意向分类专家，你的任务是根据汽车试驾邀约的外呼对话内容，对客户的意向进行分类（“高意向、低意向、无意向”）。 ",
        # "你是一个汽车销售意向分类专家，你的任务是根据汽车试驾邀约的外呼对话内容，对客户的意向进行分类（“高意向、低意向、无意向”）。 Think step by step.",
        requires_grad=True,
        role_description="system prompt to guide the LLM's reasoning strategy for accurate responses")
    model = tg.BlackboxLLM(llm_engine, system_prompt=system_prompt)

    for question_str, answer_str in val_set:
        # question_str, answer_str = val_set[0]
        # question_str = "机器人:诶，您好，我这边是小鹏汽车的官方顾问~啊，我们目前全车系0首付，还蛮划算的，要不我给您介绍一下？？?\n\n客户:嗯，不用不用，因为昨天刚去看了，不用\n\n机器人:那您昨天看的是哪款车型呢？我们最近有几款新车上市，优惠力度也很大，您可以再考虑一下？\n\n客户:等于没啥优惠力度吧。昨天给我媳妇看了M03，我自己喜欢那个刚出那个GG\n\n客户:我啥时候正好有有优惠，然后再再看看\n\n机器人:您说的GG应该是我们的G7吧，G7现在有0首付的优惠，还有置换补贴，限时赠送静音电吸门和Nappa真皮座椅，优惠力度还是挺大的。您要不来店里试驾体验一下？\n\n机器人:好的，我们活动时间比较长，您可以随时来店里详细了解。您现在方便透露一下所在的城市吗？方便的话，我可以帮您预约就近的门店。\n\n客户:嗯，不用不用，昨天已经去看了也试驾过了，然后感觉感觉都挺满意，就是在稍稍微等等一些优惠嘛，等一下优惠可以了，然后就拿着\n\n机器人:好的，理解您的想法。您看如果后续有新的优惠活动，我可以提前通知您吗？您现在方便告诉我所在的城市吗？这样我可以为您预留试驾名额。\n\n客户:石家庄这个试驾名额就不需要了，昨天已经试驾过了\n\n机器人:好的，那您后续如果有购车打算，随时可以联系我们。感谢您的时间，祝您生活愉快，再见！\n\n"
        # answer_str = "无意向"
        question = tg.Variable(question_str, role_description="question to the LLM", requires_grad=False)
        answer = tg.Variable(answer_str, role_description="answer to the question", requires_grad=False)

        # system_prompt = tg.Variable(
        #     "你是一个汽车销售意向分类专家，你的任务是根据汽车试驾邀约的外呼对话内容，对客户的意向进行分类（“高意向、低意向、无意向”）。 ",
        #     # "你是一个汽车销售意向分类专家，你的任务是根据汽车试驾邀约的外呼对话内容，对客户的意向进行分类（“高意向、低意向、无意向”）。 Think step by step.",
        #     requires_grad=True,
        #     role_description="system prompt to guide the LLM's reasoning strategy for accurate responses")
        # model = tg.BlackboxLLM(llm_engine, system_prompt=system_prompt)

        optimizer = tg.TGD(parameters=list(model.parameters()))

        prediction = model(question)
        print(f"prediction: {prediction}, label: {answer_str}")

        loss = eval_fn(inputs=dict(prediction=prediction, ground_truth_answer=answer))
        # loss = eval_fn(inputs=[question, answer, prediction])
        print(f"loss: {loss}")
        print(f"system_prompt: {system_prompt}")
        loss.backward()
        # print(f"system_prompt2: {system_prompt}")
        optimizer.step()
        print(f"system_prompt3: {system_prompt}")
        # 最新预测
        prediction2 = model(question)
        print(f"prediction2: {prediction2}, label: {answer_str}")
        print("123")


if __name__ == '__main__':
    minimum_hint_optimization_example()
