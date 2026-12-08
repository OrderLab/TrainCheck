import argparse
import datetime
import inspect
import logging
import os

import yaml

import traincheck.config.config as config
import traincheck.instrumentor as instrumentor
import traincheck.instrumentor.proxy_wrapper.proxy_config as proxy_config
import traincheck.runner as runner
from traincheck.config.config import InstrOpt
from traincheck.invariant.base_cls import (
    _NOT_SET,
    APIParam,
    Arguments,
    GroupedPreconditions,
    InputOutputParam,
    Invariant,
    Precondition,
    PreconditionClause,
    Preconditions,
    VarNameParam,
    VarTypeParam,
    read_inv_file,
)
from traincheck.invariant.consistency_relation import ConsistencyRelation
from traincheck.invariant.consistency_transient_vars import ConsistentOutputRelation
from traincheck.invariant.contain_relation import VAR_GROUP_NAME, APIContainRelation
from traincheck.invariant.DistinctArgumentRelation import DistinctArgumentRelation

FunctionInstrumentationOptions = dict[str, bool | dict[str | int, object]]


def _required_context_manager_names(invariant: Invariant) -> set[str]:
    """Collect context dependencies without evaluating or rewriting predicates.

    The parser reconstructs context liveness from __init__/__enter__/__exit__,
    then binds complete constructor inputs. A subset can omit required inputs
    or violate the parser's signature-binding contract.
    """
    conditions = invariant.precondition
    if conditions is None:
        if invariant.relation == APIContainRelation:
            raise ValueError("APIContainRelation requires invariant preconditions")
        # Other relations already permit compilation of partial hypotheses whose
        # preconditions are not assigned yet. There are no clauses to inspect;
        # this does not make the hypothesis valid for invariant checking.
        return set()
    if not isinstance(conditions, GroupedPreconditions):
        raise TypeError("Invariant precondition must be GroupedPreconditions")
    groups = conditions.grouped_preconditions
    if not isinstance(groups, dict):
        raise TypeError("Precondition groups must be a dictionary")
    names: set[str] = set()
    stem = "meta_vars.context_managers"
    prefix = f"{stem}."
    for group_name, alternatives in groups.items():
        if not isinstance(group_name, str) or not group_name:
            raise ValueError("Precondition group names must be nonempty strings")
        if not isinstance(alternatives, Preconditions):
            raise TypeError("Each precondition group must contain Preconditions")
        if not isinstance(alternatives.preconditions, list):
            raise TypeError("Precondition alternatives must be a list")
        for condition in alternatives.preconditions:
            if not isinstance(condition, Precondition):
                raise TypeError("Each alternative must be a Precondition")
            if not isinstance(condition.clauses, list):
                raise TypeError("Precondition clauses must be a list")
            for clause in condition.clauses:
                if not isinstance(clause, PreconditionClause):
                    raise TypeError("Each clause must be a PreconditionClause")
                property_name = clause.prop_name
                if not isinstance(property_name, str):
                    raise TypeError("Precondition property names must be strings")
                if property_name == stem:
                    raise ValueError("Context precondition must name a context class")
                if not property_name.startswith(prefix):
                    continue
                class_name = property_name[len(prefix) :]
                parts = class_name.split(".")
                if len(parts) < 2 or not all(part.isidentifier() for part in parts):
                    raise ValueError(f"Invalid context class name: {class_name!r}")
                names.add(class_name)
    return names


def _consistent_output_api_name(invariant: Invariant) -> str:
    """Validate the output relation's required selectors before compiling it."""
    if len(invariant.params) != 2:
        raise ValueError("ConsistentOutputRelation requires exactly two parameters")
    api, output = invariant.params
    if not isinstance(api, APIParam) or not isinstance(output, VarTypeParam):
        raise TypeError("ConsistentOutputRelation requires [APIParam, VarTypeParam]")
    for name, value in (
        ("api_full_name", api.api_full_name),
        ("var_type", output.var_type),
        ("attr_name", output.attr_name),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"ConsistentOutputRelation {name} must be a nonempty string"
            )
    if output.const_value is _NOT_SET:
        raise ValueError("ConsistentOutputRelation requires a const_value")
    return api.api_full_name


def _distinct_argument_api_name(invariant: Invariant) -> str:
    """Validate the API whose complete inputs the distinctness checker compares."""
    if len(invariant.params) != 1:
        raise ValueError("DistinctArgumentRelation requires exactly one parameter")
    api = invariant.params[0]
    if not isinstance(api, APIParam):
        raise TypeError("DistinctArgumentRelation requires an APIParam")
    if not isinstance(api.api_full_name, str) or not api.api_full_name:
        raise ValueError(
            "DistinctArgumentRelation api_full_name must be a nonempty string"
        )
    return api.api_full_name


def _requires_full_argument_metadata(arguments: Arguments, api_name: str) -> bool:
    """Retain complete inputs when the current selector cannot express a requirement.

    Missing signatures and unresolved required names are explicit unsupported
    cases. Malformed metadata is an error, even if another requirement already
    requires full collection. The caller unions this decision across all rules.
    """
    if not isinstance(api_name, str) or not api_name:
        raise ValueError("API argument requirements need a nonempty API name")
    if not isinstance(arguments.func_name, str) or arguments.func_name != api_name:
        raise ValueError("Argument function name must match its API parameter")
    requirements: object = arguments.arguments
    if not isinstance(requirements, dict):
        raise TypeError("Required argument metadata must be a dictionary")
    required_names: set[str] = set()
    for name, metadata in requirements.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Required argument names must be nonempty strings")
        if not isinstance(metadata, dict):
            raise TypeError("Each argument requirement must contain typed metadata")
        if len(metadata) != 1:
            raise ValueError("Each argument requirement must contain exactly one type")
        type_name = next(iter(metadata))
        if not isinstance(type_name, str) or not type_name:
            raise ValueError("Argument metadata type names must be nonempty strings")
        required_names.add(name)

    signature: object = arguments.signature
    if signature is not None and not isinstance(signature, inspect.Signature):
        raise TypeError("Argument signature must be inspect.Signature or None")
    if signature is None:
        return bool(required_names)
    supported_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    known_kinds = supported_kinds + (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.VAR_KEYWORD,
    )
    for name, parameter in signature.parameters.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Signature parameter names must be nonempty strings")
        if not isinstance(parameter, inspect.Parameter) or parameter.name != name:
            raise TypeError("Signature entries must be matching inspect.Parameters")
        if parameter.kind not in known_kinds:
            raise ValueError("Unknown signature parameter kind")
    return any(
        name not in signature.parameters
        or signature.parameters[name].kind not in supported_kinds
        for name in required_names
    )


def get_list_of_funcs_from_invariants(invariants: list[Invariant]) -> list[str]:
    """
    Get a list of functions from the invariants
    """
    funcs = set()
    for inv in invariants:
        for param in inv.params:
            if isinstance(param, APIParam):
                funcs.add(param.api_full_name)
    return sorted(list(funcs))


def get_per_func_instr_opts(
    invariants: list[Invariant],
) -> dict[str, FunctionInstrumentationOptions]:
    """
    Get per function instrumentation options
    """

    # TODO: for APIContainRelation that describes a variable, if the precondition is not unconditional on the variable and the API belongs to a class, then all class methods should be instrumented with `scan_proxy_in_args` set to True
    logger = logging.getLogger(__name__)
    func_instr_opts: dict[str, FunctionInstrumentationOptions] = {}
    full_argument_apis: set[str] = set()
    context_names: set[str] = set()
    for inv in invariants:
        context_names.update(_required_context_manager_names(inv))
        output_api = (
            _consistent_output_api_name(inv)
            if inv.relation == ConsistentOutputRelation
            else None
        )
        if inv.relation == DistinctArgumentRelation:
            full_argument_apis.add(_distinct_argument_api_name(inv))
        for param in inv.params:
            if isinstance(param, APIParam) or isinstance(param, InputOutputParam):
                func_name = (
                    param.api_full_name
                    if isinstance(param, APIParam)
                    else param.api_name
                )
                assert isinstance(func_name, str)
                if func_name not in func_instr_opts:
                    func_instr_opts[func_name] = {
                        "scan_proxy_in_args": False,
                        "dump_args": False,
                        "dump_ret": False,
                        "var_types_to_track": {},  # NOTE: do selective proxy dumping in APIs might interfere with correctness of the Consistency Relation Checking
                    }

            if isinstance(param, APIParam):
                func_name = param.api_full_name

                def merge(
                    a: dict[str | int, object],
                    b: dict[str | int, object],
                    path: tuple[str, ...] = (),
                ) -> dict[str | int, object]:
                    for key in b:
                        if key in a:
                            existing_value = a[key]
                            incoming_value = b[key]
                            if isinstance(existing_value, dict) and isinstance(
                                incoming_value, dict
                            ):
                                merge(
                                    existing_value, incoming_value, path + (str(key),)
                                )
                            elif existing_value != incoming_value:
                                if existing_value is None:
                                    a[key] = incoming_value
                                elif incoming_value is None:
                                    pass
                                else:
                                    raise Exception(
                                        "Conflict at "
                                        + ".".join(path + (str(key),))
                                        + f" {a[key]} != {b[key]}"
                                    )
                        else:
                            a[key] = b[key]
                    return a

                if isinstance(param.arguments, Arguments):
                    func_instr_opts[func_name]["dump_args"] = True
                    if _requires_full_argument_metadata(param.arguments, func_name):
                        full_argument_apis.add(func_name)
                    else:
                        arg_instr_opt = param.arguments.to_instr_opts_dict()
                        if "dump_args_config" in func_instr_opts[func_name]:
                            existing_config = func_instr_opts[func_name][
                                "dump_args_config"
                            ]
                            assert isinstance(existing_config, dict)
                            func_instr_opts[func_name]["dump_args_config"] = merge(
                                existing_config,
                                arg_instr_opt,
                            )
                        else:
                            func_instr_opts[func_name][
                                "dump_args_config"
                            ] = arg_instr_opt

            if isinstance(param, InputOutputParam):
                func_name = param.api_name
                assert isinstance(func_name, str)
                func_instr_opts[func_name]["dump_args"] = True
                func_instr_opts[func_name]["dump_ret"] = True
                full_argument_apis.add(func_name)
                # TODO: convert the arguments to instr_opts_dict (currently not possible as the index indicates the index of the argument/ret value among other tensors not all arguments)
                logger.debug(
                    "Currently not supporting fine-grained dumping of arguments and return values for InputOutputParam"
                )

        if output_api is not None:
            # Output-only relations use APIParam + VarTypeParam, not the
            # InputOutputParam branch above. Use the existing full return
            # metadata converter; it has no per-field return selector.
            func_instr_opts[output_api]["dump_ret"] = True

        if inv.relation == APIContainRelation:
            assert isinstance(inv.params[0], APIParam)
            assert inv.precondition is not None
            var_track_config = func_instr_opts[inv.params[0].api_full_name]["var_types_to_track"]  # type: ignore
            if isinstance(inv.params[1], (VarNameParam, VarTypeParam)):
                if (
                    VAR_GROUP_NAME in inv.precondition.get_group_names()
                    and not inv.precondition.get_group(
                        VAR_GROUP_NAME
                    ).is_unconditional()
                ):
                    # if the APIContain invariant describes a variable, and the precondition is not unconditional on the variable, then scan the arguments of the function
                    func_instr_opts[inv.params[0].api_full_name][
                        "scan_proxy_in_args"
                    ] = True
                    var_track_config[inv.params[1].var_type] = {"dump_unchanged": True}  # type: ignore
                else:
                    func_instr_opts[inv.params[0].api_full_name][
                        "scan_proxy_in_args"
                    ] = False

                    if inv.params[1].var_type not in var_track_config:  # type: ignore
                        var_track_config[inv.params[1].var_type] = {  # type: ignore
                            "dump_unchanged": False
                        }

    for context_name in sorted(context_names):
        for method_name in ("__init__", "__enter__", "__exit__"):
            function_name = f"{context_name}.{method_name}"
            if function_name not in func_instr_opts:
                func_instr_opts[function_name] = {
                    "scan_proxy_in_args": False,
                    "dump_args": False,
                    "dump_ret": False,
                    "var_types_to_track": {},
                }
        full_argument_apis.add(f"{context_name}.__init__")

    for func_name in full_argument_apis:
        func_instr_opts[func_name]["dump_args"] = True
        # Absence requests full arguments. A narrower requirement from another
        # invariant must never shrink this coverage, regardless of rule order.
        func_instr_opts[func_name].pop("dump_args_config", None)

    return func_instr_opts


def get_model_tracker_instr_opts(
    invariants: list[Invariant], config_tracker_style: str
) -> str | None:
    """
    Get model tracker instrumentation options
    """

    logger = logging.getLogger(__name__)
    need_immediate_var_tracking = False
    need_var_tracking = False
    for inv in invariants:
        if inv.relation == APIContainRelation:
            for param in inv.params:
                if isinstance(param, (VarNameParam, VarTypeParam)):
                    need_var_tracking = True
                    need_immediate_var_tracking = True
                    break
        if not need_var_tracking and inv.relation == ConsistencyRelation:
            need_immediate_var_tracking = False
            need_var_tracking = True

        if need_var_tracking and need_immediate_var_tracking:
            break

    if need_immediate_var_tracking:
        if config_tracker_style in ["proxy", "subclass"]:
            return config_tracker_style
        else:
            logger.warning(
                f"Model tracker style {config_tracker_style} is not suitable for immediate variable tracking, using 'subclass' by default instead."
            )
            return "subclass"
    elif need_var_tracking:
        if not config_tracker_style == "sampler":
            logger.warning(
                f"Model tracker style {config_tracker_style} is not suitable for non-immediate variable tracking, using 'sampler' by default instead."
            )
        return "sampler"

    return None


def dump_env(args, output_dir: str):
    with open(os.path.join(output_dir, "env_dump.txt"), "w") as f:
        f.write("Arguments:\n")
        for arg in vars(args):
            f.write(f"{arg}: {getattr(args, arg)}\n")
        f.write("\n")
        f.write("Environment Variables:\n")
        for key, value in os.environ.items():
            f.write(f"{key}: {value}\n")
        f.write("\n")
        f.write("Python Version:\n")
        f.write(f"{os.popen('python --version').read()}\n")
        f.write("\n")
        f.write("Library Versions:\n")
        f.write(
            f"{os.popen('conda list').read()}\n"
        )  # FIXME: conda list here doesn't work in OSX, >>> import os; >>> os.popen('conda list').read(); /bin/sh: conda: command not found


def get_default_output_folder(args: argparse.Namespace, start_time) -> str:
    """Get the default output directory for the trace collection
    Note that the output is only the folder name, not an absolute path
    """
    logger = logging.getLogger(__name__)
    pyfile_basename = os.path.basename(args.pyscript).split(".")[0]
    # get also the versions of the modules specified in `-t`
    modules = args.modules_to_instr
    modules_and_versions = []
    for module in modules:
        try:
            # this may not work if the module is not installed (e.g. only used locally)
            version = (
                os.popen(f"pip show {module} | grep Version")
                .read()
                .strip()
                .split(": ")[1]
            )
        except Exception as e:
            logger.warning(f"Could not get version of module {module}: {e}")
            version = "unknown"
        modules_and_versions.append(f"{module}_{version}")
    # sort the modules and versions
    modules_and_versions.sort()
    output_folder = f"traincheck_run_{pyfile_basename}_{'_'.join(modules_and_versions)}_{start_time.strftime('%Y-%m-%d_%H-%M-%S')}"
    return output_folder


def is_path_md_output_dir(output_dir: str) -> bool:
    """
    Check if the output_dir is a path to a directory
    """
    if not os.path.isdir(output_dir):
        return False

    # see if the directory contains trace_API_* files
    if any(file.startswith("trace_API_") for file in os.listdir(output_dir)):
        return True

    return False


def main():
    # First parse the deciding arguments.
    use_config_args_parser = argparse.ArgumentParser(add_help=False)
    use_config_args_parser.add_argument(
        "--use-config",
        required=False,
        action="store_true",
        help="Use the configuration file to set the arguments, additionally provided arguments will complement the configuration file but not override it",
    )
    use_config_args, _ = use_config_args_parser.parse_known_args()
    use_config = use_config_args.use_config
    cmd_args_required = not use_config

    parser = argparse.ArgumentParser(
        description="Invariant Finder for ML Pipelines in Python",
        parents=[use_config_args_parser],
    )

    ## general configs
    parser.add_argument(
        "--config",
        type=str,
        required=use_config,
        help="Path to the configuration file",
    )
    parser.add_argument(
        "-p",
        "--pyscript",
        type=str,
        required=cmd_args_required,
        help="Path to the main file of the pipeline to be analyzed",
    )
    parser.add_argument(
        "-s",
        "--shscript",
        type=str,
        required=False,
        help="""Path to the shell script that runs the python script. 
        If not provided, the python script will be run directly.""",
    )
    parser.add_argument(
        "-a",
        "--copy-all-files",
        action="store_true",
        help="""Copy all files in pyscript's folder to the result directory, 
        this is necessary if you have relative paths in your code""",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="""Directory to store the output files, if not provided, it will be 
        defaulted to traincheck_run_{pyscript_name}_{timestamp}""",
    )
    parser.add_argument(
        "--only-instr",
        action="store_true",
        help="Only instrument and dump the modified file",
    )
    parser.add_argument(
        "--instr-descriptors",
        action="store_true",
        help="""Instrument functions that can only be accessed through descriptors, 
        Set this to true if you want to instrument built-in types like torch.Tensor, 
        at the cost of larger (5x) instrumentation overhead and more interference with the program""",
    )
    parser.add_argument(
        "--profiling",
        default=False,
        action="store_true",
        help="Profile the instrumented program using py-spy, sudo may be required",
    )
    parser.add_argument(
        "-d",
        "--debug-mode",
        action="store_true",
        help="Enable debug mode for the program, insert an exception hook into the program to log the entire stack trace",
    )

    ## instrumentor configs
    parser.add_argument(
        "-t",
        "--modules-to-instr",
        nargs="*",
        help="Modules to be instrumented",
        default=config.INSTR_MODULES_TO_INSTR,
    )
    parser.add_argument(
        "--disable-scan-proxy-in-args",
        action="store_true",
        help="NOT Scan the arguments of the function for proxy objects, this will enable the infer engine to understand the relationship between the proxy objects and the functions. Overriden to False if Proxy-based variable tracking is not needed",
    )
    parser.add_argument(
        "--API-dump-stack-trace",
        action="store_true",
        help="Dump the stack trace for API calls",
    )
    parser.add_argument(
        "-i",
        "--invariants",
        nargs="*",
        help="Invariant files produced by the inference engine. If provided, we will only collect traces for APIs and variables that are related to the invariants. This can be used to speed up the trace collection. HAS TO BE USED WITHOUT `--use-full-instr` for the optimization to work properly.",
        default=None,
    )
    parser.add_argument(
        "--use-full-instr",
        action="store_true",
        help="Use full instrumentation for the instrumentor, if not set, the instrumentor may not dump traces for certain APIs in modules deemed not important (e.g. jit in torch)",
    )

    ## variable tracker configs
    parser.add_argument(
        "--models-to-track",
        nargs="*",
        help="Models to be tracked through instrumentation",
    )
    parser.add_argument(
        "--model-tracker-style",
        type=str,
        choices=["sampler", "proxy", "subclass"],
        default="subclass",
        help="Model parameter tracker: subclass (default), proxy, or sampler. Requires --models-to-track. Keep proxy explicit when checking invariants collected with proxy tracking.",
    )
    parser.add_argument(
        "--tensor-dump-format",
        choices=["hash", "stats", "full"],
        type=str,
        default="hash",
        help="The format for dumping tensors. Choose from 'hash'(default), 'stats' or 'full'.",
    )
    parser.add_argument(
        "--no-auto-var-instr",
        action="store_true",
        help="Disable automatic variable instrumentation, necessary when the default behavior of the instrumentor is not desired (e.g. cause segmentation fault)",
    )
    parser.add_argument(
        "--use-torch-compile",
        action="store_true",
        help="Indicate wthether use torch.compile to speed the model, necessary to realize compatibility",
    )

    ## instrumentation policy configs
    parser.add_argument(
        "--sampling-interval",
        type=int,
        default=None,
        help="Interval of steps to instrument (e.g., 10 for every 10th step).",
    )
    parser.add_argument(
        "--warm-up-steps",
        type=int,
        default=None,
        help="Number of initial steps to always instrument.",
    )

    args = parser.parse_args()

    # read the configuration file
    if not use_config and args.config:
        raise ValueError("Configuration file provided without --use-config flag")
    if use_config:
        config_file = args.config
        path_prefix = os.path.dirname(config_file)
        with open(config_file, "r") as f:
            config_args = yaml.safe_load(f)
        for key, value in config_args.items():
            if not hasattr(args, key):
                raise ValueError(f"Invalid configuration key: {key}")
            if key == "pyscript":
                value = os.path.join(path_prefix, value)
            if key == "shscript":
                value = os.path.join(path_prefix, value)
            setattr(args, key, value)

    # Set conditional defaults based on invariants presence
    if args.invariants:
        if args.sampling_interval is None:
            print(
                f"Setting sampling interval to default value {config.DEFAULT_CHECKING_POLICY['interval']}"
            )
            args.sampling_interval = config.DEFAULT_CHECKING_POLICY["interval"]
        if args.warm_up_steps is None:
            print(
                f"Setting warm up steps to default value {config.DEFAULT_CHECKING_POLICY['warm_up']}"
            )
            args.warm_up_steps = config.DEFAULT_CHECKING_POLICY["warm_up"]
    else:
        if args.sampling_interval is None:
            args.sampling_interval = config.INSTRUMENTATION_POLICY["interval"]
        if args.warm_up_steps is None:
            args.warm_up_steps = config.INSTRUMENTATION_POLICY["warm_up"]

    # set up logging (force=True overrides any handler already added by imported libs)
    _log_fmt = "[TrainCheck] %(levelname)s: %(message)s"
    if args.debug_mode:
        logging.basicConfig(level=logging.DEBUG, format=_log_fmt, force=True)
        os.environ["TRAINCHECK_DEBUG"] = "1"
    else:
        logging.basicConfig(level=logging.WARNING, format=_log_fmt, force=True)

    logger = logging.getLogger(__name__)

    START_TIME = datetime.datetime.now()

    output_dir = args.output_dir
    if not output_dir:
        output_dir = get_default_output_folder(args, START_TIME)
    output_dir = os.path.abspath(output_dir)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    dump_env(args, output_dir)

    # set up adjusted proxy_config
    proxy_basic_config: dict[str, int | bool | str] = {}
    for configs in [
        "debug_mode",
    ]:
        if getattr(proxy_config, configs) != getattr(args, configs):
            proxy_basic_config[configs] = getattr(args, configs)
            print(f"Setting {configs} to {getattr(args, configs)}")
    proxy_log_output_dir = os.path.join(output_dir, "proxy_log.json")
    proxy_basic_config["proxy_log_dir"] = proxy_log_output_dir

    # set up tensor_dump_format
    tensor_dump_format: dict[str, int | bool] = {}
    if args.tensor_dump_format != "hash":
        tensor_dump_format = proxy_config.tensor_dump_format  # type: ignore
        # set all to False
        for key in tensor_dump_format:
            tensor_dump_format[key] = False
        # set the chosen one to True
        tensor_dump_format[f"dump_tensor_{args.tensor_dump_format}"] = True

    auto_observer_config = proxy_config.auto_observer_config.copy()
    # call into the instrumentor
    adjusted_proxy_config: list[dict] = [
        auto_observer_config,  # Ziming: add auto_observer_config for proxy_wrapper
        proxy_basic_config,  # Ziming: add proxy_basic_config for proxy_wrapper
        tensor_dump_format,  # Ziming: add tensor_dump_format for proxy_wrapper
    ]

    # if args.disable_scan_proxy_in_args:
    scan_proxy_in_args = not args.disable_scan_proxy_in_args

    # if no proxy tracking specified in the arguments, disable the scan_proxy_in_args
    if not args.models_to_track or args.model_tracker_style == "sampler":
        scan_proxy_in_args = False

    if args.invariants:
        # selective instrumentation if invariants are provided, only funcs_to_instr will be instrumented with trace collection
        invariants = read_inv_file(args.invariants)

        instr_opts = InstrOpt(
            func_instr_opts=get_per_func_instr_opts(invariants),
            model_tracker_style=get_model_tracker_instr_opts(
                invariants, args.model_tracker_style
            ),
            disable_proxy_dumping=True,
        )
        models_to_track = (
            args.models_to_track if instr_opts.model_tracker_style else None
        )
        if models_to_track is None:
            logger.warning(
                """Model tracker is needed as per the invariants, 
but which to track is not specified in the arguments/md-config file, 
disabling model tracking."""
            )
            instr_opts.model_tracker_style = None

        with open(os.path.join(output_dir, config.INSTR_OPTS_FILE), "w") as f:
            f.write(instr_opts.to_json())
        source_code = instrumentor.instrument_file(
            path=args.pyscript,
            modules_to_instr=args.modules_to_instr,
            scan_proxy_in_args=scan_proxy_in_args,
            use_full_instr=args.use_full_instr,
            funcs_to_instr=None,
            models_to_track=models_to_track,
            model_tracker_style=instr_opts.model_tracker_style,
            adjusted_proxy_config=adjusted_proxy_config,  # type: ignore
            API_dump_stack_trace=args.API_dump_stack_trace,
            output_dir=output_dir,
            instr_descriptors=args.instr_descriptors,
            no_auto_var_instr=args.no_auto_var_instr,
            use_torch_compile=args.use_torch_compile,
            sampling_interval=args.sampling_interval,
            warm_up_steps=args.warm_up_steps,
        )
    else:
        source_code = instrumentor.instrument_file(
            path=args.pyscript,
            modules_to_instr=args.modules_to_instr,
            scan_proxy_in_args=scan_proxy_in_args,
            use_full_instr=args.use_full_instr,
            funcs_to_instr=None,
            models_to_track=args.models_to_track,
            model_tracker_style=args.model_tracker_style,
            adjusted_proxy_config=adjusted_proxy_config,  # type: ignore
            API_dump_stack_trace=args.API_dump_stack_trace,
            output_dir=output_dir,
            instr_descriptors=args.instr_descriptors,
            no_auto_var_instr=args.no_auto_var_instr,
            use_torch_compile=args.use_torch_compile,
            sampling_interval=args.sampling_interval,
            warm_up_steps=args.warm_up_steps,
        )

    if args.copy_all_files:
        # copy all files in the same directory as the pyscript to the output directory
        parent_dir = os.path.dirname(args.pyscript)
        if parent_dir == "":
            parent_dir = "."
        for file in os.listdir(parent_dir):
            if is_path_md_output_dir(
                os.path.join(parent_dir, file)
            ) or file == os.path.basename(output_dir):
                continue
            os.system(f"cp -r {os.path.join(parent_dir, file)} {output_dir}")

    # call into the program runner
    program_runner = runner.ProgramRunner(
        source_code,
        args.pyscript,
        args.shscript,
        dry_run=args.only_instr,
        profiling=args.profiling,
        output_dir=output_dir,
    )

    try:
        program_output, return_code = program_runner.run()
    except Exception as e:
        print(f"An error occurred: {e}")

    if return_code != 0:
        # exit with error code
        logger.error(
            "The program exited with error code %d, please check the logs for more details",
            return_code,
        )
        exit(return_code)

    logger.info("Trace collection done.")


if __name__ == "__main__":
    main()
