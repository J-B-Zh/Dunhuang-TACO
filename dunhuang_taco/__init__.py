from .model import DunhuangTACO

__all__ = ["DunhuangTACO", "DinoV2Retriever"]


def __getattr__(name: str):
    if name == "DinoV2Retriever":
        from .retrieval import DinoV2Retriever

        return DinoV2Retriever
    raise AttributeError(name)
