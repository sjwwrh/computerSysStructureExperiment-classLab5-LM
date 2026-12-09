import numpy
import torch
from einops import rearrange

def get_batch(ids : numpy.typing.NDArray, batch_size : int, context_length : int, device : str, starts : numpy.typing.NDArray | None = None):
    if starts is None:
        starts = numpy.random.randint(0, len(ids) - context_length, batch_size, dtype=numpy.int64)
    offsets = numpy.arange(context_length + 1)
    indices = starts[:, None] + offsets[None, :]

    ids_batch = torch.as_tensor(ids[indices], device=device).long()
    return ids_batch[:, :-1], ids_batch[:, 1:]

