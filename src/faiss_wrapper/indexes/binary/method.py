from enum import Enum


class BinaryIndexMethod(Enum):
    """
    Faiss index method for packed binary vectors, searched by Hamming distance.

    Attributes
    ----------
    FLAT
        Exact (brute-force) search.
    IVF
        Inverted file over clusters; trained on the first vectors added.
    HNSW
        Hierarchical navigable small world graph.
    HASH
        A single hash table keyed by leading bits.
    MULTI_HASH
        Several hash tables, each keyed by its own bits.
    """

    FLAT = "Flat"
    IVF = "IVF"
    HNSW = "HNSW"
    HASH = "Hash"
    MULTI_HASH = "MultiHash"
