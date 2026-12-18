"""Surrogate models of small-UAV propeller performance (thrust and power coefficients), prediction only."""
from .surrogate import BEM_INPUTS, FAMILIES, MODELS, OPERATING, VARIABLES, Surrogate, load_model
from .table import predict_rows, read_cases, write_results

__version__ = "1.0.0"
__all__ = ["load_model", "Surrogate", "read_cases", "predict_rows", "write_results",
           "MODELS", "FAMILIES", "VARIABLES", "OPERATING", "BEM_INPUTS", "__version__"]
