import tokenize as tokenize

try:
    from deepspeed.runtime.bf16_optimizer import BF16_Optimizer
except ImportError:
    pass
from torch._C._distributed_c10d import ProcessGroup

from traincheck.instrumentor.proxy_wrapper.proxy_basics import unproxy_func

#################################################
###         Proxied Torch functions


for _method_name in ("broadcast", "allreduce", "allgather"):
    _original_method: object = ProcessGroup.__dict__.get(_method_name)
    if not callable(_original_method):
        raise TypeError(f"Expected ProcessGroup.{_method_name} to be callable")
    setattr(ProcessGroup, _method_name, unproxy_func(_original_method))

# A private helper: present in every supported Python, but nothing to wrap if absent.
_original_tokenize = tokenize.__dict__.get("_tokenize")
if _original_tokenize is not None:
    setattr(tokenize, "_tokenize", unproxy_func(_original_tokenize))
if "BF16_Optimizer" in globals():
    BF16_Optimizer._flatten_dense_tensors_aligned = unproxy_func(
        BF16_Optimizer.__dict__.get("_flatten_dense_tensors_aligned")
    )
    BF16_Optimizer._update_storage_to_flattened_tensor = unproxy_func(
        BF16_Optimizer.__dict__.get("_update_storage_to_flattened_tensor")
    )
