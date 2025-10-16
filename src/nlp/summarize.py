
from abc import ABC,abstractmethod
from typing import List, Optional
from ray import serve
from transformers import pipeline

class SummarizerBase(ABC):
    @abstractmethod
    async def summarize(self,text:List[str]):
        pass


class HFSummarizer(SummarizerBase):
    def __init__(self,max_length:Optional[int]=None):
        # super().__init__()
        self._model = pipeline("summarization")
        self._max_length = max_length or 130

    @serve.batch(max_batch_size=10, batch_wait_timeout_s=0.1)
    async def summarize(self, text):
        responses= self._model(text,max_length=self._max_length,truncation=True)
        return [response.get("summary_text") for response in responses]
    

    
