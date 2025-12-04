import os
import textgrad as tg
from textgrad.tasks import load_task

os.environ["GOOGLE_API_KEY"] = "AIzaSyAdnVPnMxqGgQdjuiLWEasS7vo1kPCzytc"
llm_engine = tg.get_engine("gemini-2.5-flash")
tg.set_backward_engine("gemini-2.5-flash", override=True)

_, val_set, _, eval_fn = load_task("BBH_object_counting", llm_engine)
print(val_set)
