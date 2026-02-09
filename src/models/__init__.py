"""Model package for pix2pix training.

This package contains modules for objective functions, optimizations, and network
architectures. Models are dynamically imported based on the --model command-line flag.

To add a custom model class called 'dummy', add a file called 'dummy_model.py' and
define a subclass DummyModel inherited from BaseModel.
"""

import importlib
from src.models.base_model import BaseModel


def find_model_using_name(model_name: str):
    """Import the module "src.models.[model_name]_model" and return the model class.

    The class must be a subclass of BaseModel and its name (case-insensitive) must
    match model_name (with underscores removed) + "model".

    Args:
        model_name: Name of the model (e.g. 'pix2pix').

    Returns:
        The model class.
    """
    model_filename = "src.models." + model_name + "_model"
    modellib = importlib.import_module(model_filename)
    model = None
    target_model_name = model_name.replace("_", "") + "model"
    for name, cls in modellib.__dict__.items():
        if name.lower() == target_model_name.lower() and issubclass(cls, BaseModel):
            model = cls

    if model is None:
        print(
            f"In {model_filename}.py, there should be a subclass of BaseModel "
            f"with class name that matches {target_model_name} in lowercase."
        )
        exit(0)

    return model


def get_option_setter(model_name: str):
    """Return the static method <modify_commandline_options> of the model class."""
    model_class = find_model_using_name(model_name)
    return model_class.modify_commandline_options


def create_model(opt):
    """Create a model given the option.

    Args:
        opt: Parsed option namespace containing model configuration.

    Returns:
        An instance of the requested model.
    """
    model = find_model_using_name(opt.model)
    instance = model(opt)
    print(f"model [{type(instance).__name__}] was created")
    return instance
