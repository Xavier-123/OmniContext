import os

from pydantic import BaseModel
import dotenv

dotenv.load_dotenv()


class PriorExperience(BaseModel):
    '''--------------------- 提取先验经验参数 ---------------------'''
    max_workers: int = int(os.getenv("MAX_WORKERS", default=5))  # 并发数
    temperature: float = float(os.getenv("TEMPERATURE", default=0.7))
    train_data_file: str = os.getenv("TRAIN_DATA_FILE",
                                     default='train_data.json')  # 待提取经验的数据, train_data.json 要求格式 [{"prompt": "...", "answer": "..."}...]
    experiences_file: str = os.getenv("EXPERIENCES_FILE", default='experiences.json')  # 现有经验
    batch_size: int = int(os.getenv("BATCH_SIZE", default=4))
    epochs: int = int(os.getenv("EPOCHS", default=3))
    n: int = int(os.getenv("N", default=4))  # grpo的分组数
    compression: bool = True if os.getenv("COMPRESSION").lower() == "true" else False  # 压缩去重经验

if __name__ == '__main__':
    obj = PriorExperience()
    print(obj)
