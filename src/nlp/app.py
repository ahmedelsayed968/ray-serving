from typing import Dict, List
from fastapi import FastAPI
from nlp.ner import EntityRecognitionBase, HFEntityRecognition
from nlp.retrieve import RetrievalBase, WikiRetrieval
from nlp.summarize import HFSummarizer, SummarizerBase
from nlp.sentiment import HFSentimentAnalysis, SentimentAnalysisBase
from ray import serve
from pydantic import BaseModel

class Response(BaseModel):
    success: bool
    message: str = ""
    summary: str = ""
    named_entities: List[Dict] = []
app  =FastAPI()
deployment_config = {
    "num_replicas":2,
    "ray_actor_options":{"num_gpus":1/3,"num_cpus":1/3}
}
@serve.deployment(**deployment_config)
class DeploymentSummarizer(HFSummarizer):
    async def __call__(self, text:str):
        return await self.summarize(text)

@serve.deployment(**deployment_config)
class DeploymentSentimentAnalysis(HFSentimentAnalysis):
    async def __call__(self, text:str):
        return await self.classify(text)


@serve.deployment(**deployment_config)
class DeploymentNER(HFEntityRecognition):
    async def __call__(self, text:str):
        return await self.detect(text)

@serve.deployment
@serve.ingress(app)
class PipelineController:
    def __init__(self,
                 retrieval:RetrievalBase,
                 analyser:SentimentAnalysisBase,
                 ner:EntityRecognitionBase,
                 summarizer:SummarizerBase):
        self.ner = ner
        self.analyser = analyser
        self.summarizer = summarizer
        self.retrieval = retrieval

    @app.get("/",response_model=Response)
    async def process(self,query:str)->Response:
        query_is_positive = await self.analyser.remote(query)
        if not query_is_positive:
            return Response(success=False,message="can't process with this query")
        page_content = await self.retrieval.retrieve(query=query)
        if page_content is None or page_content=="":
            return Response(success=False,message="no relevant pages are found")
        
        # in parallel processing
        summary  = self.summarizer.remote(page_content)
        entities = self.ner.remote(page_content)
        return Response(
            success=True,
            summary= await summary,
            named_entities= await entities
        )
    
retrieval = WikiRetrieval()
summarizer= DeploymentSummarizer.bind()
analyser  = DeploymentSentimentAnalysis.bind()
ner = DeploymentNER.bind()

pipeline = PipelineController.bind(retrieval,analyser,ner,summarizer)


