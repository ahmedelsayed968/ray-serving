from abc import ABC,abstractmethod
from typing import List
from langchain_community.retrievers import WikipediaRetriever
from langchain_core.documents import Document

class RetrievalBase(ABC):
    @abstractmethod
    async def retrieve(self,query:str)->str:
        pass


class WikiRetrieval(RetrievalBase):
    def __init__(self):
        self.client = WikipediaRetriever(lang="en")

    
    async def retrieve(self,query:str):
        documents:List[Document] =  await self.client.ainvoke(input=query)
        return documents[0].page_content