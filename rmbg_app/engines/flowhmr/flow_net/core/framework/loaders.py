# Vendored from github.com/flowhmr/flowhmr flowhmr/core/framework/loaders.py @ b23040f (load_object only; module strings mapped to this package)
import importlib

_ROOT = __name__.rsplit(".core.framework.loaders", 1)[0]  # rmbg_app.engines.flowhmr.flow_net


def load_object(module_name, module_args, **extra_args):
    module_args = dict(module_args or {})
    module_path = ".".join(module_name.split(".")[:-1]).replace("/", ".")
    if module_path.startswith("flowhmr."):
        module_path = _ROOT + module_path[len("flowhmr"):]
    module = importlib.import_module(module_path)
    name = module_name.split(".")[-1]
    module_args.update(extra_args)
    return getattr(module, name)(**module_args)
