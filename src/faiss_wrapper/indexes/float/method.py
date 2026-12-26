from enum import Enum


class FloatIndexMethod(Enum):
    """
    Faiss index method for float vectors.

    Attributes
    ----------
    FLAT
        Exact (brute-force) search.
    IVF
        Inverted file over clusters; trained on the first vectors added.
    IVFPQ
        Inverted file with product quantization; trained on the first vectors added.
    HNSW
        Hierarchical navigable small world graph.
    LSH
        Locality-sensitive hashing, searched by Hamming distance of the hashes.
    """

    FLAT = "Flat"
    IVF = "IVF"
    IVFPQ = "IVFPQ"
    HNSW = "HNSW"
    LSH = "LSH"
