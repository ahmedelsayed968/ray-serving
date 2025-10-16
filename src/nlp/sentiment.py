from abc import ABC,abstractmethod
from typing import List
from transformers import pipeline
from ray import serve
class SentimentAnalysisBase(ABC):
    @abstractmethod
    async def classify(self,batch:List[str])->List[bool]:
        pass


class HFSentimentAnalysis(SentimentAnalysisBase):
    def __init__(self):
        # super().__init__()
        self._model = pipeline("sentiment-analysis")
    @serve.batch(max_batch_size=10, batch_wait_timeout_s=0.1)
    async def classify(self,batch:List[str])->List[bool]:
        results = self._model(batch)
        return [
            result['label']=="POSITIVE"
            for result in results
        ]
    


