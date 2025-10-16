from abc import ABC,abstractmethod
from typing import Dict, List
from ray import serve
from transformers import pipeline
class EntityRecognitionBase(ABC):
    @abstractmethod
    async def detect(self,batch:List[str])->List[Dict]:
        pass



class HFEntityRecognition(EntityRecognitionBase):
    def __init__(self,
                 model_name:str="dslim/bert-base-NER",
                 threshold:float=0.9):
        # super().__init__()
        self.model = pipeline("ner",model=model_name,aggregation_strategy="simple")
        self.threshold = threshold
    
    @serve.batch(max_batch_size=10, batch_wait_timeout_s=0.1)
    async def detect(self,batch:List[str])->List[Dict]:
        batch_results = self.model(batch)
        filtered_results = []
        for entry in batch_results:
            entry_filtered = []
            for detection in entry:
                if detection['score'] > self.threshold:
                    entry_filtered.append({"entity":detection.get('entity_group') or detection.get("detection"),
                                             "word":detection['word']})
            filtered_results.append(entry_filtered)
        return filtered_results


