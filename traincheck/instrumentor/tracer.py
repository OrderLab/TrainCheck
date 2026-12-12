import functools
import importlib
import inspect
import os
import pathlib
import sys
import threading
import time
import traceback
import types
from contextlib import ContextDecorator
from importlib.util import find_spec
from typing import Callable, Literal, Mapping, Optional, Sequence, TypedDict

import torch

import traincheck.config.config as config  # needed to allow for change of values after import
from traincheck.config.config import (
    INSTR_MODULES_TO_SKIP,
    SKIP_INSTR_APIS,
    WRAP_WITHOUT_DUMP,
    WRAP_WITHOUT_DUMP_WHITELIST,
)
from traincheck.instrumentor.caches import META_VARS
from traincheck.instrumentor.constructor_snapshot import constructor_receiver_snapshot
from traincheck.instrumentor.dumper import (
    convert_var_to_dict,
    dump_trace_API,
    dump_trace_VAR,
    get_instrumentation_logger_for_process,
    var_to_serializable,
)
from traincheck.instrumentor.proxy_wrapper.list_writeback import (
    ListWritebackPositions,
    call_with_list_writebacks,
    has_list_writeback,
    list_writeback_positions,
    prepare_list_writebacks,
)
from traincheck.instrumentor.proxy_wrapper.proxy_basics import (
    is_proxied,
    is_proxyparameter,
    unproxy_args_kwargs,
)
from traincheck.instrumentor.proxy_wrapper.proxy_registry import get_global_registry
from traincheck.instrumentor.replace_functions import (
    funcs_to_be_replaced,
    is_funcs_to_be_unproxied,
)
from traincheck.instrumentor.torchscript_compat import (
    preserve_torchscript_builtin,
    warn_unsupported_torchscript,
)
from traincheck.utils import get_timestamp_ns, get_unique_id, typename

_instancemethod_t = type(torch._C._distributed_c10d.ProcessGroup.broadcast)

METRIC_INSTRUMENTED_FUNC_LIST: dict[str, list[str]] = {"dump": [], "no_dump": []}

IS_INSTRUMENTING = False

# for prompt generation tasks using the transformers library (see traincheck/developer/instr_stage_annotation.py:annotate_answer_start_token_ids)
GENERATE_START_TOKEN_ID: None | int = None
GENERATE_START_TOKEN_ID_INCLUDE_START_TOKEN = False

COLLECT_OVERHEAD_METRICS = os.environ.get("COLLECT_OVERHEAD_METRICS", "0") == "1"


class _TracingThreadState(threading.local):
    # IDs remain lazy, matching get_process_thread_id's existing behavior.
    thread_id: int
    process_id: int

    def __init__(self) -> None:
        self.suppression_depth: int = 0


THREAD_DATA = _TracingThreadState()


class suppress_tracing(ContextDecorator):
    """Suppress recorder-owned calls independently per thread, exception-safely.

    Use a class rather than a generator context manager: Python 3.11+ contextlib
    assigns exception.__traceback__, which breaks frozen framework exceptions.
    Never hold this scope over the original application call.
    """

    depth: int

    def _recreate_cm(self) -> "suppress_tracing":
        # Decorated conversions may nest or run concurrently on different threads.
        return type(self)()

    def __enter__(self) -> "suppress_tracing":
        self.depth = THREAD_DATA.suppression_depth
        THREAD_DATA.suppression_depth = self.depth + 1
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> Literal[False]:
        THREAD_DATA.suppression_depth = self.depth
        return False


class application_tracing(suppress_tracing):
    """Restore application tracing while advancing a user-supplied generator."""

    def __enter__(self) -> "application_tracing":
        super().__enter__()
        THREAD_DATA.suppression_depth = 0
        return self


def tracing_suppressed() -> bool:
    return THREAD_DATA.suppression_depth > 0


class TraceLineType:
    FUNC_CALL_PRE = "function_call (pre)"
    FUNC_CALL_POST = "function_call (post)"
    FUNC_CALL_POST_EXCEPTION = "function_call (post) (exception)"
    STATE_CHANGE = "state_change"


def get_process_thread_id() -> tuple[int, int]:
    global THREAD_DATA
    # If the ID isn't cached yet, fetch and store it in this thread's local storage
    if not hasattr(THREAD_DATA, "thread_id"):
        THREAD_DATA.thread_id = threading.get_ident()

    if not hasattr(THREAD_DATA, "process_id"):
        THREAD_DATA.process_id = os.getpid()

    return THREAD_DATA.process_id, THREAD_DATA.thread_id


def is_c_level_function(original_function):
    return not hasattr(original_function, "__code__")


def get_meta_vars() -> dict:
    """Deprecated: use meta_vars directly"""
    return META_VARS


def get_owner_class(func):
    # Works for unbound functions defined on a class.
    qualname = getattr(func, "__qualname__", "")
    if "." not in qualname:
        return None  # not a class method
    owner_path = qualname.rsplit(".", 1)[0]  # e.g., "Optimizer"
    mod = inspect.getmodule(func)
    if mod is None:
        mod = importlib.import_module(func.__module__)
    owner = mod
    for part in owner_path.split("."):
        owner = getattr(owner, part, None)
        if owner is None:
            return None
    return owner


class SerializedArguments(TypedDict):
    args: dict[int, dict[str, object]]
    kwargs: dict[str, dict[str, object]]


@suppress_tracing()
def to_dict_args_kwargs(
    args: Sequence[object],
    kwargs: Mapping[str, object],
    dump_args_config: Mapping[str, object] | None = None,
    *,
    is_constructor: bool = False,
    constructor_receiver_name: str | None = None,
) -> SerializedArguments:
    def serialize_argument(index: int, argument: object) -> dict[str, object]:
        argument_config = (
            dump_args_config[str(index)] if dump_args_config is not None else None
        )
        if index == 0 and is_constructor:
            return constructor_receiver_snapshot(argument, argument_config)
        if dump_args_config is None:
            return var_to_serializable(argument)
        return var_to_serializable(argument, argument_config)

    def serialize_keyword(name: str, argument: object) -> dict[str, object]:
        argument_config = (
            dump_args_config[name] if dump_args_config is not None else None
        )
        if is_constructor and name == constructor_receiver_name:
            return constructor_receiver_snapshot(argument, argument_config)
        if dump_args_config is None:
            return var_to_serializable(argument)
        return var_to_serializable(argument, argument_config)

    if dump_args_config is None:
        result: SerializedArguments = {
            "args": {i: serialize_argument(i, arg) for i, arg in enumerate(args)},
            "kwargs": {k: serialize_keyword(k, v) for k, v in kwargs.items()},
        }
    else:
        result = {"args": {}, "kwargs": {}}
        args_dicts: dict[int, dict[str, object]] = {}
        kwargs_dicts: dict[str, dict[str, object]] = {}
        for i, arg in enumerate(args):
            if str(i) in dump_args_config:
                args_dicts[i] = serialize_argument(i, arg)

        for k, v in kwargs.items():
            if k in dump_args_config:
                kwargs_dicts[k] = serialize_keyword(k, v)

        result["args"] = args_dicts
        result["kwargs"] = kwargs_dicts
    return result


@suppress_tracing()
def to_dict_return_value(result) -> dict | list[dict]:
    result_dict: dict | list[dict]
    if isinstance(result, tuple):
        result_dict = [var_to_serializable(r) for r in result]
    else:
        result_dict = var_to_serializable(result)

    return result_dict


def function_wrapper(
    original_function: Callable[..., object],
    original_function_name: str,
    is_bound_method: bool,
    scan_proxy_in_args: bool,
    dump_stack_trace: bool,
    dump_args: bool,
    dump_args_config: Mapping[str, object] | None,
    dump_ret: bool,
    dump_ret_config: Mapping[str, object] | None,
    trigger_var_dump: bool,
    var_dump_config: dict[str, object] | None,
    need_unproxy_args_kwargs: bool,
    is_constructor: bool,
    constructor_receiver_name: str | None,
    *args: object,
    **kwargs: object,
) -> object:
    """Instrumentation for Function

    When using this wrapper, pass in the control parameters as positional arguments, as any kwargs are passed to the original function.
    If you used keyword arguments for the control parameters, you may see errors like:
        TypeError: function_wrapper() got multiple values for argument 'arg_name'
    """

    global PROCESS_ID

    if config.DISABLE_WRAPPER or tracing_suppressed():
        # TODO: all meta vars update should be done outside the function_wrapper (e.g. step increment) by applying a separate wrapper
        return original_function(*args, **kwargs)

    if sys.meta_path is None:
        # Interpreter is shutting down: the import system is already torn down,
        # so any serialization path that imports a module would raise
        # "ImportError: sys.meta_path is None". Instrumented functions can still
        # be invoked from finalizers (e.g. CheckpointManager.__del__), so skip
        # tracing here and just delegate to the original function.
        return original_function(*args, **kwargs)

    if IS_INSTRUMENTING:
        # during instrumentation, skip the dumping to avoid infinite recursion
        # and interference with the import system
        return original_function(*args, **kwargs)

    with suppress_tracing():
        if COLLECT_OVERHEAD_METRICS:
            ENTER_PERF_TIME = time.perf_counter()

        func_call_id = get_unique_id()
        process_id, thread_id = get_process_thread_id()

        pre_meta_vars = get_meta_vars()
        if is_constructor:
            # Missing receivers are left to the original initializer to reject.
            receiver_id = (
                id(args[0])
                if args
                else (
                    id(kwargs[constructor_receiver_name])
                    if constructor_receiver_name is not None
                    and constructor_receiver_name in kwargs
                    else None
                )
            )
        else:
            receiver_id = None if not is_bound_method else id(args[0])

        pre_record = {
            "func_call_id": func_call_id,
            "thread_id": thread_id,
            "process_id": process_id,
            "meta_vars": pre_meta_vars,
            "type": TraceLineType.FUNC_CALL_PRE,
            "function": original_function_name,
            "is_bound_method": is_bound_method,
            "obj_id": receiver_id,
        }

        if dump_stack_trace:
            pre_record["stack_trace"] = traceback.format_stack()

        if scan_proxy_in_args:
            proxy_in_args = []

            def find_proxy_in_args(args):
                for i, arg in enumerate(args):
                    if is_proxied(arg) or is_proxyparameter(arg):
                        proxy_in_args.append(arg)
                    elif type(arg) in [list, tuple]:
                        find_proxy_in_args(arg)
                    elif isinstance(arg, types.GeneratorType) and not isinstance(
                        arg, tuple
                    ):
                        with application_tracing():
                            arg_list = list(arg)
                        args[i] = iter(arg_list)
                        find_proxy_in_args(arg_list)

            # An initializer receiver may not support even proxy-marker lookup.
            # Preserve it untouched while scanning the ordinary arguments.
            receiver_prefix = args[:1] if is_constructor else ()
            scanned_args = list(args[1:] if is_constructor else args)
            find_proxy_in_args(scanned_args)
            args = receiver_prefix + tuple(scanned_args)

            if proxy_in_args:
                if "proxy_obj_names" not in pre_record:
                    pre_record["proxy_obj_names"] = []
                for proxy in proxy_in_args:
                    if is_proxyparameter(proxy):
                        pre_record["proxy_obj_names"].append(
                            [proxy.__dict__["var_name"], "Parameter"]
                        )
                    else:
                        pre_record["proxy_obj_names"].append(
                            [proxy.__dict__["var_name"], type(proxy._obj).__name__]
                        )
        if dump_args:
            dict_args_kwargs = to_dict_args_kwargs(
                args,
                kwargs,
                dump_args_config,
                is_constructor=is_constructor,
                constructor_receiver_name=constructor_receiver_name,
            )
            pre_record["args"] = dict_args_kwargs["args"]
            pre_record["kwargs"] = dict_args_kwargs["kwargs"]
        dump_trace_API(pre_record)

        if trigger_var_dump:
            """Mimicking the behavior the observer wrapper: pre-observe"""
            get_global_registry().dump_modified(
                dump_loc=original_function_name, dump_config=var_dump_config
            )

        # The caller's arguments, kept only for calls with registered list
        # write-backs; every other call keeps the direct call below.
        writeback_caller: tuple[tuple[object, ...], dict[str, object]] | None = None
        if need_unproxy_args_kwargs:
            if has_list_writeback(original_function_name):
                writeback_caller = (args, kwargs)
            # Construct the actual receiver, never an object obtained by reading
            # proxy metadata from its partially initialized state.
            if is_constructor:
                ordinary_kwargs = {
                    key: value
                    for key, value in kwargs.items()
                    if key != constructor_receiver_name
                }
                ordinary_args, converted_kwargs = unproxy_args_kwargs(
                    args[1:], ordinary_kwargs
                )
                args = args[:1] + tuple(ordinary_args)
                kwargs = {
                    key: (
                        value
                        if key == constructor_receiver_name
                        else converted_kwargs[key]
                    )
                    for key, value in kwargs.items()
                }
            else:
                args, kwargs = unproxy_args_kwargs(args, kwargs)

    try:
        if COLLECT_OVERHEAD_METRICS:
            ORIG_ENTER_PERF_TIME = time.perf_counter()
        if writeback_caller is None:
            result = original_function(*args, **kwargs)
        else:
            # Inside the traced call, so a registry mismatch is recorded as the
            # call's exception like any other failure.
            result = call_with_registered_list_writebacks(
                original_function,
                original_function_name,
                writeback_caller[0],
                writeback_caller[1],
                args,
                kwargs,
            )
        if COLLECT_OVERHEAD_METRICS:
            ORIG_EXIT_PERF_TIME = time.perf_counter()
    except Exception as e:
        with suppress_tracing():
            if COLLECT_OVERHEAD_METRICS:
                ORIG_EXIT_PERF_TIME = time.perf_counter()

            if trigger_var_dump:
                """Mimicking the behavior the observer wrapper: post-observe"""
                get_global_registry().dump_modified(
                    dump_loc=original_function_name, dump_config=var_dump_config
                )

            dump_trace_API(
                {
                    "func_call_id": func_call_id,
                    "thread_id": thread_id,
                    "process_id": process_id,
                    "meta_vars": pre_meta_vars,
                    "type": TraceLineType.FUNC_CALL_POST_EXCEPTION,
                    "function": original_function_name,
                    "exception": typename(e, is_runtime=True),
                    "exception_msg": str(e),
                    "is_bound_method": is_bound_method,
                    "obj_id": receiver_id,
                },
            )

            if COLLECT_OVERHEAD_METRICS:
                EXIT_PERF_TIME = time.perf_counter()
                print(
                    f"WRAPPER TIME: {original_function_name},{ORIG_EXIT_PERF_TIME - ORIG_ENTER_PERF_TIME},{EXIT_PERF_TIME - ENTER_PERF_TIME}"
                )
            raise e

    with suppress_tracing():
        if trigger_var_dump:
            get_global_registry().dump_modified(
                dump_loc=original_function_name, dump_config=var_dump_config
            )

        post_record = {
            "func_call_id": func_call_id,
            "thread_id": thread_id,
            "process_id": process_id,
            "meta_vars": pre_meta_vars,
            "type": TraceLineType.FUNC_CALL_POST,
            "function": original_function_name,
            "is_bound_method": is_bound_method,
            "obj_id": receiver_id,
        }

        result_to_dump = result

        # if the current function name is transformers.generate, then we will dump the response tokens only, let's see.
        # a concrete name: "transformers.models.whisper.modeling_whisper.WhisperForConditionalGeneration.generate"
        # we want a pattern that abstracts the specific model name
        pattern = "transformers.models.*.generate"
        # find matches in the pattern
        import re

        if (
            GENERATE_START_TOKEN_ID is not None
            and re.match(pattern, original_function_name)
            and isinstance(result, torch.Tensor)
        ):
            print(f"Found match for {original_function_name}")
            # the first dimension is the batch size, and each corresponds to a separate response, let's try to match the batch size with the start token ids first
            response_starting_indices = []
            for i in range(result.size(0)):
                # try to find the match of the start token ids in the response
                response = result[i]
                # Find all indices where the start_token_id matches
                matches = (response == GENERATE_START_TOKEN_ID).nonzero(as_tuple=True)[
                    0
                ]
                indexes = matches.tolist()
                if len(indexes) == 0:
                    # No occurrences found
                    print(
                        f"start_token_id ({GENERATE_START_TOKEN_ID}) not found in response {i}"
                    )
                    start_index = -1  # Handle case where token is not found
                elif len(indexes) > 1:
                    # Multiple occurrences found, raise an error
                    raise ValueError(
                        f"Multiple occurrences of start_token_id ({GENERATE_START_TOKEN_ID}) found in response {i}: {matches.tolist()}"
                    )
                else:
                    # Single occurrence found, get the index
                    start_index = indexes[0]
                    if not GENERATE_START_TOKEN_ID_INCLUDE_START_TOKEN:
                        start_index += 1

                response_starting_indices.append(start_index)

            # compute the length of each response
            response_lengths = []
            for i in range(result.size(0)):
                response = result[i]
                start_index = response_starting_indices[i]
                if start_index == -1:
                    response_lengths.append(0)
                else:
                    response_lengths.append(response.size(0) - start_index)

            result_to_dump = result.detach()
            setattr(
                result_to_dump,
                "_TRAINCHECK_RESPONSE_STARTING_INDICES",
                response_starting_indices,
            )
            setattr(result_to_dump, "_TRAINCHECK_RESPONSE_LENGTHS", response_lengths)

            print(response_starting_indices)
            print(response_lengths)
        if dump_ret:
            post_record["return_values"] = to_dict_return_value(result_to_dump)
        dump_trace_API(post_record)

        if COLLECT_OVERHEAD_METRICS:
            EXIT_PERF_TIME = time.perf_counter()
            print(
                f"WRAPPER TIME: {original_function_name},{ORIG_EXIT_PERF_TIME - ORIG_ENTER_PERF_TIME},{EXIT_PERF_TIME - ENTER_PERF_TIME}"
            )
        return result


def core_wrapper_proxy(original_function, *args, **kwargs):
    """Core wrapper that only handles unproxying for built-in functions."""
    if tracing_suppressed():
        return original_function(*args, **kwargs)

    with suppress_tracing():
        args, kwargs = unproxy_args_kwargs(args, kwargs)
    return original_function(*args, **kwargs)


def call_with_registered_list_writebacks(
    original_function: Callable[..., object],
    original_function_name: str,
    caller_args: Sequence[object],
    caller_kwargs: Mapping[str, object],
    args: Sequence[object],
    kwargs: Mapping[str, object],
) -> object:
    """Call ``original_function`` with unproxied ``args``/``kwargs`` and write
    back the list slots registered for ``original_function_name``.

    ``function_wrapper`` has no wrap-time state of its own, so the registered
    parameters are resolved here on each call; this runs only for registered
    APIs that the tracer unproxies.
    """
    with suppress_tracing():
        positions = list_writeback_positions(original_function, original_function_name)
        assert positions is not None, f"{original_function_name} is not registered"
        pending = prepare_list_writebacks(
            original_function_name, positions, caller_args, caller_kwargs, args, kwargs
        )
    return call_with_list_writebacks(original_function, pending, args, kwargs)


def core_wrapper_proxy_list_writeback(
    original_function: Callable[..., object],
    original_function_name: str,
    positions: ListWritebackPositions,
    *args: object,
    **kwargs: object,
) -> object:
    """``core_wrapper_proxy`` for APIs with registered list write-backs."""
    if tracing_suppressed():
        return original_function(*args, **kwargs)

    with suppress_tracing():
        callee_args, callee_kwargs = unproxy_args_kwargs(args, kwargs)
        pending = prepare_list_writebacks(
            original_function_name,
            positions,
            args,
            kwargs,
            callee_args,
            callee_kwargs,
        )
    return call_with_list_writebacks(
        original_function, pending, callee_args, callee_kwargs
    )


def wrapper(
    original_function: Callable[..., object],
    is_bound_method: bool,
    scan_proxy_in_args: bool,
    dump_stack_trace: bool,
    disable_dump: bool = False,
    dump_args: bool = True,
    dump_args_config: dict[str, object] | None = None,
    dump_ret: bool = True,
    dump_ret_config: dict[str, object] | None = None,
    handle_proxy: bool = True,
    trigger_var_dump: bool = False,
    var_dump_config: dict[str, object] | None = None,
    is_constructor: bool = False,
) -> Callable[..., object]:
    # Supplied by class traversal, not guessed from a function name or the
    # spelling of its first parameter. Direct wrapper callers opt in explicitly.
    is_bound_method = is_bound_method or is_constructor
    constructor_receiver_name: str | None = None
    if is_constructor:
        try:
            parameters = tuple(inspect.signature(original_function).parameters.values())
        except ValueError:
            if isinstance(original_function, types.FunctionType):
                raise
            # Native callables may lack a signature; Python's normal construction
            # still supplies the receiver positionally. No keyword name is guessed.
            pass
        else:
            if (
                parameters
                and parameters[0].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            ):
                constructor_receiver_name = parameters[0].name
    is_builtin = is_c_level_function(original_function)
    need_unproxy_args_kwargs = handle_proxy and (
        is_builtin or is_funcs_to_be_unproxied(original_function)
    )
    original_function_name = typename(original_function)
    # Resolved once here, so a registry entry that does not match the installed
    # library fails at instrumentation time.
    writeback_positions = (
        list_writeback_positions(original_function, original_function_name)
        if need_unproxy_args_kwargs
        else None
    )
    # determine statically whether to dump the trace
    if not disable_dump:
        METRIC_INSTRUMENTED_FUNC_LIST["dump"].append(original_function_name)

        @functools.wraps(original_function)
        def wrapped(*args: object, **kwargs: object) -> object:
            return function_wrapper(
                original_function,
                original_function_name,
                is_bound_method,
                scan_proxy_in_args,
                dump_stack_trace,
                dump_args,
                dump_args_config,
                dump_ret,
                dump_ret_config,
                trigger_var_dump,
                var_dump_config,
                need_unproxy_args_kwargs,
                is_constructor,
                constructor_receiver_name,
                *args,
                **kwargs,
            )

    else:
        METRIC_INSTRUMENTED_FUNC_LIST["no_dump"].append(original_function_name)
        if writeback_positions is not None:
            positions = writeback_positions

            @functools.wraps(original_function)
            def wrapped(*args: object, **kwargs: object) -> object:
                return core_wrapper_proxy_list_writeback(
                    original_function,
                    original_function_name,
                    positions,
                    *args,
                    **kwargs,
                )

        elif need_unproxy_args_kwargs:

            @functools.wraps(original_function)
            def wrapped(*args: object, **kwargs: object) -> object:
                return core_wrapper_proxy(original_function, *args, **kwargs)

        else:

            @functools.wraps(original_function)
            def wrapped(*args: object, **kwargs: object) -> object:
                return original_function(*args, **kwargs)

    # Function attributes are runtime instrumentation metadata, attached after
    # functools.wraps copies the original function's attributes.
    setattr(wrapped, "_traincheck_original_function", original_function)
    setattr(wrapped, "_traincheck_instrumented", True)
    setattr(wrapped, "_traincheck_dump_disabled", disable_dump)
    builtin_preservation = preserve_torchscript_builtin(
        original_function, wrapped, torch
    )
    setattr(wrapped, "_traincheck_torchscript_builtin", builtin_preservation)
    if builtin_preservation["status"] == "unsupported-private-api":
        warn_unsupported_torchscript()
    return wrapped


# https://stackoverflow.com/a/63851681/9201239
def get_all_subclasses(cls):
    subclass_list = []

    def recurse(cl):
        for subclass in cl.__subclasses__():
            subclass_list.append(subclass)
            recurse(subclass)

    recurse(cls)
    return set(subclass_list)


def log_instrumentation_progress(
    depth: int,
    msg: str,
    attr: object | None,
    attr_name: str | None,
    pymodule: types.ModuleType | type,
):
    if attr_name is None:
        attr_name = ""
    get_instrumentation_logger_for_process().info(
        f"Depth: {depth}, {msg}: {attr_name}, {typename(attr) if attr is not None else 'attr not provided'}, {typename(pymodule)}"
    )


def _is_instrumentable_attr(attr: object) -> bool:
    """Check attribute kind without triggering lazy descriptor or __getattr__ hooks."""
    attr_type = type(attr)
    if issubclass(
        attr_type,
        (
            types.FunctionType,
            types.BuiltinFunctionType,
            _instancemethod_t,
            types.ModuleType,
            type,
        ),
    ):
        return True
    return config.INSTR_DESCRIPTORS and "method_descriptor" in str(attr_type)


modules_or_cls_id_instrumented = set()


def mark_module_or_cls_as_visited(module: object):
    # not using a flag here as some classes do not allow setting attributes or flags
    # the goal of marking the module as visited is to avoid cycles in the module graph
    modules_or_cls_id_instrumented.add(id(module))


def is_module_or_cls_instrumented(module: object) -> bool:
    return id(module) in modules_or_cls_id_instrumented


def is_API_instrumented(obj: Callable) -> bool:
    # APIs has to be marked with a flag as ids will be changed after instrumentation, and also having the same id would mean that the object is not instrumented (e.g. multiple references to the same object)
    try:
        # we cannot use hasattr as it would trigger the __getattr__ method of the object, and can lead to exceptions at https://github.com/pytorch/pytorch/blob/main/torch/_ops.py#L1029-L1031
        return obj.__dict__.get("_traincheck_instrumented", False)
    except Exception:
        # a wrapped API would have __dict__ and have the flag
        return False


def is_API_bound_method(obj: Callable) -> bool:
    """We will see if the object will be a bound method or not. If the object is a bound method, we will return True, else False"""
    logger = get_instrumentation_logger_for_process()

    signature = None
    # handle the case where the object is already a bound method, theoretically, this should not happen
    if inspect.ismethod(obj):
        logger.warning(f"Object is already a bound method: {obj}")
        return True

    # handle the case where the object is a method not instantiated yet, e.g. torch.optim.Adam.step is a method, but not a bound method yet
    try:
        signature = inspect.signature(obj)
    except (
        ValueError
    ) as e:  # inspect.signature raises ValueError if no signature is found, TypeError if obj is not a callable
        logger.debug(f"Error in inspect.signature: {e}")
        return False
    param_names = list(signature.parameters.keys())
    return len(param_names) > 0 and "self" == param_names[0]


def get_module_path_from_file_path(file_path: str, root_module: str) -> str | None:
    # import root_module and get root module
    if (
        not file_path.endswith(".py")
        or not os.path.exists(file_path)
        or f"/{root_module}/" not in file_path
    ):
        return None

    # get the location of the root module
    spec = find_spec(root_module)
    if spec is None or spec.origin is None:
        # raise error
        raise ImportError(f"Cannot locate root module {root_module!r}")

    # get the path to the root module
    root_module_path = pathlib.PurePath(spec.origin).parent

    # parse file_path into a Path object (requires file I/O)
    file_path_obj = pathlib.Path(file_path).resolve()

    try:
        # remove the root module from file_path_obj
        relative_path = file_path_obj.relative_to(root_module_path)
    except ValueError:
        # file_path is not under root module
        raise ImportError(f"File path is not under root module {root_module!r}")

    # strip off .py
    module_name = str(relative_path.with_suffix(""))

    # replace / with .
    return f"{root_module}.{module_name.replace('/', '.')}"


class Instrumentor:
    def __init__(
        self,
        target: (
            types.ModuleType
            | type
            | types.FunctionType
            | types.BuiltinFunctionType
            | types.BuiltinMethodType
        ),
        scan_proxy_in_args: bool,
        use_full_instr: bool,
        funcs_to_instr: Optional[list[str]] = None,
        API_dump_stack_trace: bool = False,
        sampling_interval: int = 1,
        warm_up_steps: int = 1,
    ):
        """
        Instruments the specified target with additional tracing functionality.

        Args:
            target:
                The module, class, or function to instrument.
                Note: Instrumenting functions is not supported; calling this will do nothing.
            scan_proxy_in_args (bool):
                Whether to scan the arguments of the function for proxy objects.
                Enabling this will allow the instrumentor to log the proxy objects in the function arguments,
                which can be useful to establish the causal relationship between the proxy objects and the function calls.
                Enabling this leads to a mild 2% overhead on 84911.
            use_full_instr (bool):
                Whether to dump trace for all APIs. If False, APIs in certain modules deemed to be not important (e.g. `jit` in `torch`) will not have trace being dumped.
                Refer to WRAP_WITHOUT_DUMP in config.py for the list of functions/modules that will have the dump disabled.
            funcs_to_instr (Optional[List[Callable]]):
                An optional list of functions that are of interest for invariant inference.
                If provided, all functions not in this list will be instrumented with dump disabled,
                and the functions in this list will be instrumented with dump enabled. NOTE: If this list is provided, use_full_str must be set to False. WRAP_WITHOUT_DUMP will be ignored.
            API_dump_stack_trace (bool):
                Whether to dump the stack trace of the function call. Enabling this will add the stack trace to the trace log.
            sampling_interval (int):
                The interval for sampling-based instrumentation. Every Nth step will be instrumented. Defaults to 1.
            warm_up_steps (int):
                The number of initial steps to always instrument. Defaults to 0.

        Indirectly, at initialization, the instrumentor will also load the instr_opts.json file if it exists.
        This file is automatically generated by the `collect_trace` script when `--invariants` is provided.
        The user should not need to interact with this file directly.

        """

        self.instrumenting = True
        if isinstance(target, types.ModuleType):
            self.root_module = target.__name__.split(".")[0]
        elif inspect.isclass(target):
            self.root_module = target.__module__.split(".")[0]
        elif callable(target):
            get_instrumentation_logger_for_process().warning(
                f"""Unsupported target {target}. This instrumentor does not support function, 
                due to inability to swap the original function with the wrapper function 
                in the namespace. However, you can use the wrapper function directly by 
                setting 
                    `func = wrapper(func)`
                """
            )
            self.instrumenting = False
        else:
            get_instrumentation_logger_for_process().warning(
                f"Unsupported target {target}. This instrumentor only supports module, class."
            )
            self.instrumenting = False
        self.instrumented_count = 0
        self.target = target
        self.scan_proxy_in_args = scan_proxy_in_args
        self.use_full_instr = use_full_instr
        self.funcs_to_instr = funcs_to_instr
        self.API_dump_stack_trace = API_dump_stack_trace
        self.instr_opts = config.load_instr_opts()

        self.sampling_interval = sampling_interval
        self.warm_up_steps = warm_up_steps
        # set to config too
        if self.sampling_interval:
            config.INSTRUMENTATION_POLICY["interval"] = self.sampling_interval
        if self.warm_up_steps:
            config.INSTRUMENTATION_POLICY["warm_up"] = self.warm_up_steps

        if self.funcs_to_instr is not None and self.use_full_instr:
            get_instrumentation_logger_for_process().fatal(
                "Invariants are provided but use_full_instr is True. Selective instrumentation cannot be done. Please remove the `--use-full-instr` flag or remove the invariants"
            )
            raise ValueError(
                "Invariants are provided but use_full_instr is True. Selective instrumentation cannot be done. Please remove the `--use-full-instr` flag or remove the invariants"
            )

        if self.funcs_to_instr is not None:
            get_instrumentation_logger_for_process().info(
                f"Functions of interest for invariant inference: {self.funcs_to_instr}"
            )

    def instrument(self) -> int:
        import warnings

        if not self.instrumenting:
            return 0

        global IS_INSTRUMENTING
        IS_INSTRUMENTING = True

        try:
            import torch.utils._device as _tc_torch_device

            _tc_torch_device._device_constructors()
        except Exception:
            pass

        visited_file_paths: set[str] = set()

        first_pass_instrumented_count = 0
        get_instrumentation_logger_for_process().info(
            "First pass: Recursive scan of the module"
        )
        assert isinstance(self.target, (types.ModuleType, type)), "Invalid target"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first_pass_instrumented_count += self._instrument_module(
                self.target, visited_file_paths, True, 0
            )
        get_instrumentation_logger_for_process().info(
            "Files scanned %s", "\n".join(sorted(visited_file_paths))
        )
        get_instrumentation_logger_for_process().info(
            "First pass instrumented %d functions", first_pass_instrumented_count
        )

        get_instrumentation_logger_for_process().info(
            "Second pass: Direct instrumentation of the files"
        )
        second_pass_instrumented_count = 0
        for file_path in sorted(visited_file_paths):
            module_path = get_module_path_from_file_path(file_path, self.root_module)
            if module_path is None or "__init__" in module_path:
                get_instrumentation_logger_for_process().info(
                    f"Skipping file {file_path}"
                )
                continue

            get_instrumentation_logger_for_process().info(
                f"Instrumenting module {module_path}"
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pymodule = importlib.import_module(module_path)
                second_pass_instrumented_count += self._instrument_module(
                    pymodule,
                    visited_file_paths,
                    False,
                    0,
                )
        get_instrumentation_logger_for_process().info(
            "Second pass instrumented %d functions", second_pass_instrumented_count
        )

        self.instrumented_count = (
            first_pass_instrumented_count + second_pass_instrumented_count
        )

        # sort the instrumented functions by their name
        METRIC_INSTRUMENTED_FUNC_LIST["dump"] = sorted(
            METRIC_INSTRUMENTED_FUNC_LIST["dump"]
        )
        METRIC_INSTRUMENTED_FUNC_LIST["no_dump"] = sorted(
            METRIC_INSTRUMENTED_FUNC_LIST["no_dump"]
        )

        # dump the instrumented functions
        get_instrumentation_logger_for_process().info(
            "Functions instrumented with trace dumping enabled:\n%s",
            "\n".join(METRIC_INSTRUMENTED_FUNC_LIST["dump"]),
        )
        get_instrumentation_logger_for_process().info(
            "Functions instrumented with trace dumping disabled:\n%s",
            "\n".join(METRIC_INSTRUMENTED_FUNC_LIST["no_dump"]),
        )

        # do some simple checking for correctness:
        # 1. if funcs_to_instr is provided, then METRIC_INSTRUMENTED_FUNC_LIST["dump"] should be equal to funcs_to_instr
        if self.funcs_to_instr is not None:
            # assert set(METRIC_INSTRUMENTED_FUNC_LIST["dump"]) == set(
            #     self.funcs_to_instr
            # ), f"METRIC_INSTRUMENTED_FUNC_LIST['dump'] != funcs_to_instr, diff: {set(METRIC_INSTRUMENTED_FUNC_LIST['dump']) ^ set(self.funcs_to_instr)}"
            assert set(METRIC_INSTRUMENTED_FUNC_LIST["dump"]).issubset(
                set(self.funcs_to_instr)
            ), f"Actual functions being instrumented are not a subset of the functions required by the provided invariants, diff: {set(METRIC_INSTRUMENTED_FUNC_LIST['dump']) ^ set(self.funcs_to_instr)}"

            if set(METRIC_INSTRUMENTED_FUNC_LIST["dump"]) != set(self.funcs_to_instr):
                get_instrumentation_logger_for_process().warning(
                    f"Not all functions required by the provided invariants are instrumented (e.g. due to transfering ), some invariants might not be active at all, funcs not instrumented: {set(METRIC_INSTRUMENTED_FUNC_LIST['dump']) ^ set(self.funcs_to_instr)}"
                )  # TODO: report a number of functions not instrumented and thus the invariants that will not be active

        IS_INSTRUMENTING = False
        return self.instrumented_count

    def _should_skip_module_or_cls(self, pymodule: object) -> str | None:
        module_or_cls = "class" if inspect.isclass(pymodule) else "module"

        if typename(pymodule) in INSTR_MODULES_TO_SKIP:
            return f"Skipping {module_or_cls} as it is in INSTR_MODULES_TO_SKIP"

        for modules_to_skip_prefix in INSTR_MODULES_TO_SKIP:
            if typename(pymodule).startswith(modules_to_skip_prefix):
                return f"Skipping {module_or_cls} as it is in INSTR_MODULES_TO_SKIP"

        if not typename(pymodule).startswith(self.root_module):
            return f"Skipping {module_or_cls} as it does not belong to the target"

        return None

    def _should_skip_instr_attr(self, attr_name: str, pymodule: object) -> str | None:
        # 1. skip attrs with no objects (e.g. __abstractmethods__ and C extension functions)
        attr = pymodule.__dict__.get(attr_name, None)
        if attr is None:
            # try getting it in case it is a descriptor (almost certainly will be)
            try:
                attr = getattr(pymodule, attr_name)
                if not (
                    config.INSTR_DESCRIPTORS and "method_descriptor" in str(type(attr))
                ):
                    # print("TRIGGERED", attr_name)
                    attr = None
            except Exception:
                pass

        if attr is None:
            return "Skipping attribute as it is None"

        # 2. Skip if the attribute is already instrumented
        if is_API_instrumented(attr):
            return "Skipping attribute as it is already instrumented"

        if type(attr).__name__ == "_OpNamespace":
            return "Skipping attribute as it is _OpNamespace (calling typename on it will raise an exception)"

        # 3. Instrumenting inspect.getfile lead to --> TypeError: module, class, method, function, traceback, frame, or code object was expected, got builtin_function_or_method"
        if "getfile" in attr_name:  # cannot handle getfile correctly
            return "Skipping attribute as it is getfile"

        # Skip non-instrumentable instances before calling repr()/typename(), which invoke
        # __getattr__ on lazy singletons such as torch.backends.cuda.cufft_plan_cache.
        if not _is_instrumentable_attr(attr):
            return "Skipping non-instrumentable attribute"

        # 3. Skip magic methods except __init__ and __call__ # TODO: try if __init__ and __call__ can be instrumented
        if (
            attr_name.startswith("__")
            and attr_name.endswith("__")
            and attr_name not in ["__init__", "__call__", "__enter__", "__exit__"]
        ):
            return "Skipping magic functions"

        if type(attr).__name__ == "_ClassNamespace":
            return "Skipping attribute as it is _ClassNamespace and getting the qualname will raise an exception"

        attr_full_name = typename(attr)
        # 4. Skip if the attribute is in INSTR_MODULES_TO_SKIP | MANUAL CONFIG
        if attr_full_name in INSTR_MODULES_TO_SKIP:
            return "Skipping attribute as it is one of INSTR_MODULES_TO_SKIP"

        # 5. Skip if the attribute is in modules_to_skip_prefix | MANUAL CONFIG
        for modules_to_skip_prefix in INSTR_MODULES_TO_SKIP:
            if attr_full_name.startswith(modules_to_skip_prefix):
                return "Skipping attribute as it is in INSTR_MODULES_TO_SKIP"

        # 6. Skip if the attribute does not belong to the target root module
        if not attr_full_name.startswith(self.root_module) and not (
            config.INSTR_DESCRIPTORS
            and ("method_descriptor" in attr_full_name or "Tensor" in attr_full_name)
        ):
            # builtin methods in torch.Tensor's qualname does not start with torch for some reason
            return "Skipping attribute as it does not belong to the root module"

        # 7. Skip if the user has specified to skip the attribute
        if attr_full_name in SKIP_INSTR_APIS:
            return "Skipping attribute as it is in SKIP_INSTR_APIS"

        return None

    def should_disable_dump(self, attr) -> bool:
        """Check if the dump should be disabled for the attribute.
        If use_full_instr is True, then the dump will not be disabled.
        If funcs_to_instr is provided, then the dump will be disabled for all functions except the ones in funcs_to_instr.
        If the attribute is in WRAP_WITHOUT_DUMP, then the dump will be disabled. Otherwise, the dump will not be disabled.
        """

        logger = get_instrumentation_logger_for_process()

        if self.use_full_instr:
            return False

        if self.funcs_to_instr is not None:
            if typename(attr) in self.funcs_to_instr:
                return False
            return True

        attr_name = typename(attr)
        for wrap_without_dump_module in WRAP_WITHOUT_DUMP:
            whitelist_modules = [
                w
                for w in WRAP_WITHOUT_DUMP_WHITELIST
                if w.startswith(wrap_without_dump_module)
            ]
            if attr_name.startswith(wrap_without_dump_module) and not any(
                attr_name.startswith(w) for w in whitelist_modules
            ):
                logger.debug(
                    f"Skipping dump for {attr_name} as it is in WRAP_WITHOUT_DUMP {wrap_without_dump_module}"
                )
                return True
        return False

    def get_wrapped_function(
        self, func_obj: Callable[..., object], *, is_constructor: bool = False
    ) -> Callable[..., object]:
        """Get the wrapped function for the provided function object,
        based on the instrumentation options provided in instr_opts.json.
        """
        tracker_style = (
            self.instr_opts.model_tracker_style
            if self.instr_opts is not None
            else config.MODEL_TRACKER_STYLE
        )
        used_proxy = tracker_style == "proxy"  # TODO: refactor this:
        if self.instr_opts is None:
            # inference stage instrumentation
            return wrapper(
                func_obj,
                is_bound_method=is_API_bound_method(func_obj),
                scan_proxy_in_args=self.scan_proxy_in_args,
                disable_dump=self.should_disable_dump(func_obj),
                dump_stack_trace=self.API_dump_stack_trace,
                handle_proxy=used_proxy,
                is_constructor=is_constructor,
            )
        else:
            # checking stage instrumentation
            func_name = typename(func_obj)
            if func_name not in self.instr_opts.funcs_instr_opts:
                return wrapper(
                    func_obj,
                    is_bound_method=False,
                    scan_proxy_in_args=False,
                    dump_stack_trace=False,
                    disable_dump=True,
                    handle_proxy=used_proxy,
                    is_constructor=is_constructor,
                )

            func_instr_opt = self.instr_opts.funcs_instr_opts[func_name]
            return wrapper(
                func_obj,
                is_bound_method=is_API_bound_method(func_obj),
                scan_proxy_in_args=func_instr_opt["scan_proxy_in_args"],
                disable_dump=self.should_disable_dump(func_obj),
                dump_stack_trace=self.API_dump_stack_trace,
                dump_args=func_instr_opt["dump_args"],
                dump_args_config=(
                    func_instr_opt["dump_args_config"]
                    if "dump_args_config" in func_instr_opt
                    else None
                ),  # TODO: refactor this existence check | None indicates that everything should be dumped
                dump_ret=func_instr_opt["dump_ret"],
                dump_ret_config=(
                    func_instr_opt["dump_ret_config"]
                    if "dump_ret_config" in func_instr_opt
                    else None
                ),
                handle_proxy=used_proxy,
                is_constructor=is_constructor,
                trigger_var_dump=self.instr_opts.disable_proxy_dumping
                and len(func_instr_opt["var_types_to_track"]) > 0,
                var_dump_config=func_instr_opt["var_types_to_track"],
            )

    def _instrument_module(
        self,
        pymodule: types.ModuleType | type[object],
        visited_file_paths: set[str],
        recurse_into_sub_module: bool,
        depth: int,
    ) -> int:
        target_name = pymodule.__name__

        if not recurse_into_sub_module and inspect.ismodule(pymodule):
            # not recurse_into_sub_module means that we are in the second pass, and we are directly instrumenting the module
            # we should not skip the module even if it is already instrumented as the first pass might have skipped private functions
            pass
        else:
            if is_module_or_cls_instrumented(pymodule):
                module_or_cls = "class" if inspect.isclass(pymodule) else "module"
                get_instrumentation_logger_for_process().info(
                    f"Depth: {depth}, Skipping {module_or_cls}: {target_name}, Reason: Already instrumented"
                )
                return 0

        # if pymodule in instrumented_modules or pymodule in skipped_modules:
        if reason := self._should_skip_module_or_cls(pymodule):
            get_instrumentation_logger_for_process().info(
                f"Depth: {depth}, Skipping module: {target_name}, Reason: {reason}"
            )
            return 0

        get_instrumentation_logger_for_process().info(
            f"Depth: {depth}, Instrumenting module: {target_name}"
        )

        mark_module_or_cls_as_visited(pymodule)

        count_wrapped = 0
        for attr_name in dir(pymodule):
            attr = pymodule.__dict__.get(attr_name)
            if attr is None:
                # try access this attribute to handle lazy loading
                try:
                    attr = getattr(pymodule, attr_name)
                except Exception as e:
                    get_instrumentation_logger_for_process().debug(
                        f"Depth: {depth}, lazy loading failed for attribute: {attr_name}, Module: {target_name}: {e}"
                    )
                    continue

            if reason := self._should_skip_instr_attr(attr_name, pymodule):
                get_instrumentation_logger_for_process().debug(
                    f"Depth: {depth}, Skipping attribute: {attr_name}, Reason: {reason}, Module: {target_name}"
                )
                continue

            try:
                file_path = inspect.getsourcefile(attr)  # type: ignore
                if file_path is not None:
                    visited_file_paths.add(file_path)
            except Exception:
                pass

            if isinstance(
                attr, (types.FunctionType, types.BuiltinFunctionType, _instancemethod_t)
            ) or (
                config.INSTR_DESCRIPTORS and "method_descriptor" in str(type(attr))
            ):  # instrumented with potential accuracy issues as descriptor-controlled method access might change what to return based on given information, but is needed to get tensor method invocations
                assert callable(attr), f"{attr} is not callable"
                assert not (
                    recurse_into_sub_module and is_API_instrumented(attr)
                ), f"{attr} is already instrumented"
                if not recurse_into_sub_module and is_API_instrumented(attr):
                    log_instrumentation_progress(
                        depth,
                        "Skipping function as it is already instrumented",
                        attr,
                        attr_name,
                        pymodule,
                    )
                    continue
                log_instrumentation_progress(
                    depth, "Instrumenting function", attr, attr_name, pymodule
                )

                if typename(attr) in funcs_to_be_replaced:
                    get_instrumentation_logger_for_process().info(
                        f"Replacing function {typename(attr)} with funcs_to_be_replaced[typename(attr)]"
                    )
                    attr = funcs_to_be_replaced[typename(attr)]

                wrapped = self.get_wrapped_function(
                    attr,
                    is_constructor=inspect.isclass(pymodule)
                    and attr_name == "__init__",
                )
                try:
                    setattr(pymodule, attr_name, wrapped)
                except Exception as e:
                    # handling immutable types and attrs that have no setters
                    log_instrumentation_progress(
                        depth,
                        f"Skipping function due to error: {e}",
                        attr,
                        attr_name,
                        pymodule,
                    )
                    continue
                count_wrapped += 1
            elif inspect.isclass(attr):
                log_instrumentation_progress(
                    depth, "Recursing into class", attr, attr_name, pymodule
                )
                count_wrapped += self._instrument_module(
                    attr,
                    visited_file_paths,
                    recurse_into_sub_module,
                    depth + 1,
                )
            elif recurse_into_sub_module and isinstance(attr, types.ModuleType):
                log_instrumentation_progress(
                    depth, "Recursing into module", attr, attr_name, pymodule
                )
                count_wrapped += self._instrument_module(
                    attr,
                    visited_file_paths,
                    recurse_into_sub_module,
                    depth + 1,
                )
            else:
                msg = "Not instrumenting"
                if (
                    "method_descriptor" in str(type(attr))
                    and not config.INSTR_DESCRIPTORS
                ):
                    msg = "Not instrumenting because it is a method descriptor and config.INSTR_DESCRIPTORS is False"
                log_instrumentation_progress(depth, msg, attr, attr_name, pymodule)

        log_instrumentation_progress(
            depth,
            f"Finished instrumenting module with {count_wrapped} functions wrapped",
            None,
            None,
            pymodule,
        )
        return count_wrapped


class VarSampler:
    """
    Tracker for the state of a variable. This variable itself cannot be reassigned, i.e. var.attr = new_value is allowed but not var = new_var.

    Currently only suports torch models.

    The difference of this class with StatefulVarObserver is that this class does not keep track of the previous state of the variable.
    Only the current state is dumped during each observation, regardless of whether the state has changed or not.
    """

    def __init__(self, var, var_name: str):
        # Get the current thread object
        if isinstance(var, list):
            assert (
                len(var) == 1
            ), "Currently only supports single variable, please use multiple observers for multiple variables."
            var = var[0]
        assert isinstance(var, torch.nn.Module), "Currently only supports torch models."
        self.var = var
        self.var_name = var_name

        """DANGEROUS: This param_version tracking is used to track the version of the parameters, so that we can skip the parameters that have not changed.
            However, the `_version` attribute is only bumped when inplace ops (ones with a `_` suffix) like `add_` are called. This means this trick only
            applies to model parameters which should be updated inplace for memory efficiency. 

            However, this trick will not apply to any other variables that are not updated inplace. For example, if you have a variable `x` and you do `x = x + 1`,
            the `_version` of `x` will not be updated and the observer will not be able to detect the change.

            **Many of the activations and intermediate tensors are not updated inplace, so this observer will not be able to detect the changes in those tensors.**
        """
        self.param_versions = {}  # type: ignore
        timestamp = get_timestamp_ns()

        curr_meta_vars = get_meta_vars()
        for param in self._get_state_copy():
            attributes = param["attributes"]

            dump_trace_VAR(
                {
                    "var_name": param["name"],
                    "var_type": param["type"],
                    "process_id": os.getpid(),
                    "thread_id": threading.current_thread().ident,
                    "meta_vars": curr_meta_vars,
                    "type": TraceLineType.STATE_CHANGE,
                    "attributes": attributes,
                    "time": timestamp,
                }
            )

    def _get_state_copy(self):
        state_copy = []
        for name, param in self.var.named_parameters():
            param_global_name = self.var_name + "." + name
            self.param_versions[param_global_name] = param._version
            state_copy.append(
                {
                    "name": param_global_name,
                    "type": typename(param),
                    "attributes": convert_var_to_dict(param),
                }
            )
        return state_copy

    def dump_sample(self):
        """The function is called to observe the state of the model. Each call to this function will
        1. Get the current state of the model
        2. Log the state
        """

        timestamp = get_timestamp_ns()

        curr_meta_vars = get_meta_vars()
        for param in self._get_state_copy():
            dump_trace_VAR(
                {
                    "var_name": param["name"],
                    "var_type": param["type"],  # FIXME: hardcoding the type for now
                    "process_id": os.getpid(),
                    "thread_id": threading.current_thread().ident,
                    "meta_vars": curr_meta_vars,
                    "type": TraceLineType.STATE_CHANGE,
                    "attributes": param["attributes"],
                    "time": timestamp,
                }
            )

    def register_hook(self, optimizer: torch.optim.Optimizer):
        # register a post step hook to observe the state of the model after each step
        def hook(optimizer, *args, **kwargs):
            self.dump_sample()

        optimizer.register_step_post_hook(hook)
