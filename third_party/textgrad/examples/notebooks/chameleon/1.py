# import os
#
# import textgrad as tg
#
# os.environ["GOOGLE_API_KEY"] = "AIzaSyAdnVPnMxqGgQdjuiLWEasS7vo1kPCzytc"
#
# # 设置反向传播引擎
# tg.set_backward_engine("gemini-2.5-flash", override=True)
#
# # 获取初始响应
# model = tg.BlackboxLLM("gemini-2.5-flash")
#
# question_string = ("如果晒干25件衬衫需要1小时，那么晒干30件衬衫需要多长时间？逐步推理")
#
#
# question = tg.Variable(question_string, role_description="问题", requires_grad=False)
# answer = model(question)
#
# # 优化答案
# answer.set_role_description("简洁准确的答案")
# optimizer = tg.TGD(parameters=[answer])
# evaluation_instruction = ("这是一个问题：[question_string]，"
#                           "评估任何给定的答案，"
#                           "要聪明、逻辑性强且非常批判，"
#                           "只需提供简洁的反馈")
# loss_fn = tg.TextLoss(evaluation_instruction)
#
# loss = loss_fn(answer)
# loss.backward()
# optimizer.step()
#
# print(answer.value)



import os
import textgrad as tg

os.environ["GOOGLE_API_KEY"] = "AIzaSyAdnVPnMxqGgQdjuiLWEasS7vo1kPCzytc"

# 1. 设置用于提供反馈的LLM引擎（例如：gpt-4o）
tg.set_backward_engine("gemini-2.5-flash", override=True)
model = tg.BlackboxLLM("gemini-2.5-flash")

# 2. 定义你的评估标准
evaluation_instruction = """
对于给定的答案，请评估其逻辑是否严谨，事实是否准确。
请特别指出其中的错误，并提供清晰的改进建议。请保持反馈的批判性和建设性。
"""
loss_fn = tg.TextLoss(evaluation_instruction)

# 3. 定义一个需要优化的文本变量
data = [
    "机器人:诶，您好，我这边是小鹏汽车的官方顾问~现在小鹏G7已经上市了，限时可享0首付和2年0息的金融权益哈，您看要不了解一下？？？\n\n客户:多买了一个，要我要退一个\n\n机器人:是这样，您之前参加过我们的活动吧。现在我们G7有新的限时优惠，您可以享受2年0息金融方案或5000元选装基金二选一，还有赠送价值4000元的前/后排静音电吸门以及价值8000元的Nappa真皮座椅。您有兴趣来店里试驾体验一下吗？\n\n客户:还没用过\n\n客户:你没领取啊\n\n机器人:嗯，没关系，您现在试驾体验一下，对我们G7的性能和配置会有更直观的了解。要不我给您预约个试驾名额？请问您目前在哪个城市呢？\n\n机器人:是这样的，您之前预留的手机号码参加了我们的活动，现在G7有新的优惠政策，您有兴趣来店里试驾体验一下吗？请问您目前在哪个城市呢？\n\n客户:昆山、苏州\n\n机器人:好的，您是在昆山还是苏州呢？请具体告诉我一个城市，这样我可以为您安排最近的门店。\n\n客户:昆山\n\n机器人:好的，您是在昆山的哪个区或具体地点呢？\n\n客户:八层\n\n客户:要删掉\n\n机器人:好的，您是在昆山的哪个具体地点的八层呢？请告诉我具体一点，这样我可以为您安排最近的门店。\n\n机器人:好的，那我确认一下，您是在昆山的具体哪个地点的八层吗？请告诉我具体一点，这样我可以为您安排最近的门店。如果方便的话，可以告诉我具体地址吗？\n\n客户:他等\n\n机器人:好的，那我确认一下，您是在昆山的哪个具体地点的八层、是吗？请告诉我具体一点，这样我可以为您安排最近的门店。\n\n客户:啊，你其他的\n\n机器人:好的，那请问您是在昆山的具体哪个地点呢？这样我可以为您安排最近的门店。\n\n客户:他骗我\n\n机器人:嗯，没关系，那您方便告诉我您在昆山的具体地点吗？这样我可以为您安排最近的门店。\n\n客户:花城\n\n机器人:好的，您是在昆山花城的具体哪个位置呢？这样我可以为您安排最近的门店。\n\n客户:老板\n\n机器人:好的，那我确认一下，您是在昆山花城的哪个具体位置、是吗？请告诉我具体一点，这样我可以为您安排最近的门店。\n\n客户:就是15分钟\n\n机器人:好的，那我确认一下，您是在昆山花城的位置、是吗？这样我可以为您安排最近的门店。请问您是在昆山花城的具体哪个位置呢？\n\n客户:那\n\n机器人:我没太听清您说的问题，您能再说一遍吗？\n\n客户高意向接受试驾邀约。",
    "机器人:诶，您好，我这边是小鹏汽车的官方顾问~啊，我们目前全车系0首付，还蛮划算的，要不我给您介绍一下？？?\n\n客户:喂，你好\n\n机器人:您好，我这边是小鹏汽车的官方顾问，我们最近有夏日活动，全车系的购车优惠力度大，包括低至0首付，最长可贷五年的购车政策，部分车型还有高额限时钜惠，或一千五百度电卡。您感兴趣吗？\n\n客户:嗯，我之后再去看吧\n\n机器人:嗯，没关系的，那我下次再联系您吧，您看明天方便吗？\n\n客户:主，我现在\n\n机器人:您现在不太方便是吗？我们这次活动优惠力度很大，您可以考虑一下，要不我先给您预约个试驾名额，您看可以吗？\n\n客户:好的\n\n机器人:好的，那请问您目前在哪个城市呢？\n\n客户:嗯，下过的\n\n机器人:嗯，好的，您是在哪个城市呢？可以麻烦您确认一下吗？\n\n客户:宁夏固原\n\n机器人:了解了，您是在宁夏固原，那请问您是在固原的具体哪个地方呢？\n\n客户:金永新\n\n机器人:好的，麻烦您再确认一下，您是在宁夏固原的哪个地方呢？是金永新这个地方吗？\n\n客户:啊\n\n机器人:我没太听清您说的问题，您能再说一遍吗？\n\n客户:我先挂了\n\n机器人:好的，感谢您的接听，如需试驾或咨询，欢迎随时联系我们，祝您生活愉快、再见！\n\n客户低意向接受试驾邀约。",
    "机器人:诶，您好，我这边是小鹏汽车的官方顾问~啊，我们目前全车系0首付，还蛮划算的，要不我给您介绍一下？？?\n\n客户:嗯，不用不用，因为昨天刚去看了，不用\n\n机器人:那您昨天看的是哪款车型呢？我们最近有几款新车上市，优惠力度也很大，您可以再考虑一下？\n\n客户:等于没啥优惠力度吧。昨天给我媳妇看了M03，我自己喜欢那个刚出那个GG\n\n客户:我啥时候正好有有优惠，然后再再看看\n\n机器人:您说的GG应该是我们的G7吧，G7现在有0首付的优惠，还有置换补贴，限时赠送静音电吸门和Nappa真皮座椅，优惠力度还是挺大的。您要不来店里试驾体验一下？\n\n机器人:好的，我们活动时间比较长，您可以随时来店里详细了解。您现在方便透露一下所在的城市吗？方便的话，我可以帮您预约就近的门店。\n\n客户:嗯，不用不用，昨天已经去看了也试驾过了，然后感觉感觉都挺满意，就是在稍稍微等等一些优惠嘛，等一下优惠可以了，然后就拿着\n\n机器人:好的，理解您的想法。您看如果后续有新的优惠活动，我可以提前通知您吗？您现在方便告诉我所在的城市吗？这样我可以为您预留试驾名额。\n\n客户:石家庄这个试驾名额就不需要了，昨天已经试驾过了\n\n机器人:好的，那您后续如果有购车打算，随时可以联系我们。感谢您的时间，祝您生活愉快，再见！\n\n客户无意向接受试驾邀约。",
]
import time
for initial_answer in data:

    # 定义问题变量（通常不需要梯度）
    question_string = ("机器人:诶，您好，我这边是小鹏汽车的官方顾问~啊，我们目前全车系0首付，还蛮划算的，要不我给您介绍一下？？?\n\n客户:嗯，不用不用，因为昨天刚去看了，不用\n\n机器人:那您昨天看的是哪款车型呢？我们最近有几款新车上市，优惠力度也很大，您可以再考虑一下？\n\n客户:等于没啥优惠力度吧。昨天给我媳妇看了M03，我自己喜欢那个刚出那个GG\n\n客户:我啥时候正好有有优惠，然后再再看看\n\n机器人:您说的GG应该是我们的G7吧，G7现在有0首付的优惠，还有置换补贴，限时赠送静音电吸门和Nappa真皮座椅，优惠力度还是挺大的。您要不来店里试驾体验一下？\n\n机器人:好的，我们活动时间比较长，您可以随时来店里详细了解。您现在方便透露一下所在的城市吗？方便的话，我可以帮您预约就近的门店。\n\n客户:嗯，不用不用，昨天已经去看了也试驾过了，然后感觉感觉都挺满意，就是在稍稍微等等一些优惠嘛，等一下优惠可以了，然后就拿着\n\n机器人:好的，理解您的想法。您看如果后续有新的优惠活动，我可以提前通知您吗？您现在方便告诉我所在的城市吗？这样我可以为您预留试驾名额。\n\n客户:石家庄这个试驾名额就不需要了，昨天已经试驾过了\n\n机器人:好的，那您后续如果有购车打算，随时可以联系我们。感谢您的时间，祝您生活愉快，再见！\n\n"
                       "根据以上对话判断客户试驾是“高意向、低意向、无意向”的哪一类。")
    question = tg.Variable(question_string, role_description="question to the LLM", requires_grad=False)

    # initial_answer = "太阳是绕着地球转的。"
    t1 = time.time()
    answer_variable = tg.Variable("无意向", role_description="关于客户接受试驾邀约的意向程度", requires_grad=True)

    # 模型根据问题生成初始答案
    answer = model(question)
    # answer = model(question, answer)

    # 通过自然语言定义你希望如何评估答案
    evaluation_instruction = """
    请你评估以下答案的质量。请重点关注：
    1. 答案的事实准确性。
    2. 逻辑的严谨性。
    3. 是否直接回应了问题。
    请提供具体的改进建议。
    """
    llm_engine = tg.get_engine(engine_name="gemini-2.5-flash")  # gemini
    # loss_fn = tg.TextLoss(evaluation_instruction)
    loss_fn = tg.loss.MultiFieldEvaluation(
        tg.Variable(evaluation_instruction, role_description="evaluation instruction", requires_grad=False),
        # evaluation_instruction,
        role_descriptions=["AI预测的意向", "客户真实意向"],
        engine=llm_engine,
        # system_prompt=["", ""]
    )

    # 初始化优化器，并传入需要优化的变量（例如答案）
    optimizer = tg.TGD(parameters=[answer])

    # 设置迭代次数
    num_iterations = 3
    for i in range(num_iterations):
        print(f"--- 第 {i + 1} 次迭代 ---")

        # 前向传播：计算当前答案的损失
        # loss = loss_fn(answer)
        loss = loss_fn([answer, answer_variable])
        print(f"当前损失: {loss.value}")

        # 反向传播：计算文本梯度（即改进建议）
        loss.backward()

        # 🎯 关键步骤：捕获中间过程信息
        # 1. 查看文本梯度（改进建议）
        if answer.gradients:
            print("文本梯度（改进建议）:", list(answer.gradients)[-1])  # 查看最新的梯度

        # 2. 查看当前答案状态
        print("当前答案:", answer.value)

        # 3. 使用优化器更新答案
        optimizer.step()

        # 4. 清空梯度，为下一次迭代准备
        optimizer.zero_grad()
        print("\n")


    # # 4. 计算损失并反向传播以获取梯度
    # loss = loss_fn(answer_variable)
    # loss.backward()
    #
    # # 5. 使用优化器更新答案
    # optimizer = tg.TGD(parameters=[answer_variable])
    # optimizer.step()

    # # 打印优化后的答案
    # t2 = time.time()
    # print(answer_variable.value)
    # print(t2 - t1)
    # print()