#!/usr/bin/env python3
"""api.json (from parse.py) -> C++ bindings for the y-- library OpenNN, plus coverage.txt that lists every public
declaration as bound or skipped, with the reason.
usage: generate.py api.json docs.txt <output folder>"""
import json, os, re, sys
from collections import OrderedDict, defaultdict

api = json.load(open(sys.argv[1]))
OUT = sys.argv[3]
CLASSES, ENUMS = api["classes"], api["enums"]

# --------------------------------------------------------------------------------------------- enums
# Every fixed set of values is a y-- Enum whose members are numbered 0, 1, ... in the order listed here. The C++ enums
# of OpenNN, and the vocabularies OpenNN takes as strings ("Input", "Target", "MeanStandardDeviation", ...), travel
# the same way: the wrapper turns the member into the C++ enum or into the string OpenNN parses, and back.
OWNER_PREFIXED = {"Correlation::Method", "Correlation::Form", "InputsSelection::StoppingCondition", "NeuronSelection::StoppingCondition", "Optimizer::StoppingCondition"}
ENUM_YNAME = {k: (k.replace("::", "") if k in OWNER_PREFIXED else k.split("::")[-1]) for k in ENUMS}
STR_ENUMS = OrderedDict([  # y-- name -> (doc, the strings OpenNN accepts)
    ("ActivationFunction", ("An activation function of a layer. LOGISTIC is the same as SIGMOID; SOFTMAX is for the last layer of a classifier (Dense2d only).",
                            ["Sigmoid", "HyperbolicTangent", "Linear", "RectifiedLinear", "ScaledExponentialLinear", "Softmax", "Logistic"])),
    ("LossMethod", ("A loss for TrainingStrategy.set_loss.", ["MeanSquaredError", "NormalizedSquaredError", "WeightedSquaredError", "MinkowskiError", "CrossEntropyError2d", "CrossEntropyError3d"])),
    ("OptimizationAlgorithm", ("An optimizer for TrainingStrategy.set_optimization_algorithm.", ["AdaptiveMomentEstimation", "StochasticGradientDescent", "QuasiNewtonMethod", "LevenbergMarquardt"])),
    ("InputsSelectionMethod", ("An inputs selection algorithm for ModelSelection.set_inputs_selection.", ["GrowingInputs", "GeneticAlgorithm"])),
    ("NeuronsSelectionMethod", ("A neurons selection algorithm for ModelSelection.set_neurons_selection.", ["GrowingNeurons"])),
    ("VariableRole", ("What a variable is used for. INPUT_TARGET and DECODER are set by OpenNN's own algorithms.", ["Input", "Target", "Time", "Decoder", "InputTarget", "None"])),
    ("SampleRole", ("The set a sample belongs to; NONE leaves it out.", ["Training", "Validation", "Testing", "None"])),
    ("Scaler", ("How a variable is scaled.", ["None", "MinimumMaximum", "MeanStandardDeviation", "StandardDeviation", "Logarithm", "ImageMinMax"])),
    ("ConvolutionType", ("The padding of a Convolutional layer.", ["Valid", "Same"])),
])
def usnake(w):
    if w.isupper() or "_" in w: return w.upper()
    w = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", w)
    w = re.sub(r"(?<=[a-z])(?=[0-9])", "_", w)
    return w.upper()
# (parsed class, method or "__construct__") -> {argument index: enum}: a string argument that holds one of its words
_R, _S, _A = "VariableRole", "SampleRole", "ActivationFunction"
STR_PARAMS = {
    ("Dataset", "get_samples_number"): {0: _S}, ("Dataset", "get_sample_indices"): {0: _S}, ("Dataset", "get_data_samples"): {0: _S}, ("Dataset", "get_data"): {0: _S, 1: _R},
    ("TimeSeriesDataset", "get_data"): {0: _S, 1: _R}, ("Dataset", "calculate_means"): {0: _S, 1: _R}, ("Dataset", "calculate_negatives"): {1: _S},
    ("Dataset", "get_variables_number"): {0: _R}, ("Dataset", "get_variables"): {0: _R}, ("Dataset", "get_variable_indices"): {0: _R}, ("Dataset", "get_variable_names"): {0: _R},
    ("Dataset", "get_features_number"): {0: _R}, ("Dataset", "get_feature_names"): {0: _R}, ("Dataset", "get_feature_indices"): {0: _R}, ("Dataset", "get_shape"): {0: _R},
    ("Dataset", "get_feature_scalers"): {0: _R}, ("Dataset", "get_feature_data"): {0: _R}, ("Dataset", "calculate_feature_descriptives"): {0: _R},
    ("Dataset", "scale_features"): {0: _R}, ("Dataset", "unscale_features"): {0: _R}, ("ImageDataset", "scale_features"): {0: _R}, ("ImageDataset", "unscale_features"): {0: _R},
    ("Dataset", "set_shape"): {0: _R}, ("Dataset", "set_variables"): {0: _R},
    ("Dataset", "set_sample_roles"): {0: _S, 1: _S}, ("Dataset", "set_sample_role"): {1: _S}, ("Dataset", "set_variable_roles"): {0: _R}, ("Dataset", "set_variable_role"): {1: _R},
    ("Dataset", "set_variable_scalers"): {0: "Scaler"}, ("Dataset", "set_codification"): {0: "Codification"}, ("Dataset", "set_missing_values_method"): {0: "MissingValuesMethod"},
    ("Dataset", "set_separator_name"): {0: "Separator"},
    ("Dense", "__construct__"): {2: _A, 3: _A}, ("Dense", "set"): {2: _A, 3: _A}, ("Dense", "set_activation_function"): {0: _A},
    ("Convolutional", "__construct__"): {2: _A, 4: "ConvolutionType"}, ("Convolutional", "set"): {2: _A, 4: "ConvolutionType"},
    ("Convolutional", "set_activation_function"): {0: _A}, ("Convolutional", "set_convolution_type"): {0: "ConvolutionType"}, ("Recurrent", "set_activation_function"): {0: _A},
    ("Pooling", "__construct__"): {4: "PoolingMethod"}, ("Pooling", "set"): {4: "PoolingMethod"}, ("Pooling", "set_pooling_method"): {0: "PoolingMethod"},
    ("Pooling3d", "set_pooling_method"): {0: "PoolingMethod"}, ("Bounding", "set_bounding_method"): {0: "BoundingMethod"}, ("Loss", "set_regularization_method"): {0: "RegularizationMethod"},
    ("Scaling", "set_scalers"): {0: "Scaler"}, ("Unscaling", "set_scalers"): {0: "Scaler"}, ("Variable", "set_scaler"): {0: "Scaler"}, ("Variable", "set_role"): {0: _R},
    ("Variable", "set_type"): {0: "VariableType"},
    ("TrainingStrategy", "set_loss"): {0: "LossMethod"}, ("TrainingStrategy", "set_optimization_algorithm"): {0: "OptimizationAlgorithm"},
    ("ModelSelection", "set_inputs_selection"): {0: "InputsSelectionMethod"}, ("ModelSelection", "set_neurons_selection"): {0: "NeuronsSelectionMethod"},
    ("ResponseOptimization", "get_variables_and_descriptives"): {0: _R}, ("ResponseOptimization", "get_original_domain"): {0: _R},
}
# (parsed class, method) -> enum: a string result that holds one of its words
STR_RETS = {
    ("Dataset", "get_sample_role"): _S, ("Dataset", "get_sample_roles"): _S, ("Dataset", "get_feature_scalers"): "Scaler", ("Scaling", "get_scalers"): "Scaler", ("Unscaling", "get_scalers"): "Scaler",
    ("Dense", "get_activation_function"): _A, ("Convolutional", "get_activation_function"): _A, ("Recurrent", "get_activation_function"): _A,
    ("Convolutional", "get_convolution_type"): "ConvolutionType", ("Pooling", "get_pooling_method"): "PoolingMethod", ("Bounding", "get_bounding_method_string"): "BoundingMethod",
    ("Dataset", "get_missing_values_method_string"): "MissingValuesMethod", ("Dataset", "get_separator_name"): "Separator", ("Loss", "get_regularization_method"): "RegularizationMethod",
    ("Variable", "get_role"): _R, ("Variable", "get_type_string"): "VariableType",
}
# string fields of the structs that travel as dicts
STR_FIELDS = {("Variable", "role"): _R, ("Variable", "scaler"): "Scaler"}
ALL_ENUMS = [(y, doc, words, None) for y, (doc, words) in STR_ENUMS.items()]
ALL_ENUMS += [(ENUM_YNAME[k], "OpenNN's %s." % k.replace("::", "."), v, k) for k, v in ENUMS.items() if k != "Language"]

# --------------------------------------------------------------------------------------------- what is bound
# families: root -> members; a member's C++ type and its y-- name. Template layers get one y-- class per instance.
LAYER_INSTANCES = OrderedDict([("Addition3d", "Addition<3>"), ("Addition4d", "Addition<4>"), ("Bounding", "Bounding"), ("Convolutional", "Convolutional"),
    ("Dense2d", "Dense<2>"), ("Dense3d", "Dense<3>"), ("Embedding", "Embedding"), ("Flatten2d", "Flatten<2>"), ("Flatten3d", "Flatten<3>"), ("Flatten4d", "Flatten<4>"),
    ("MultiHeadAttention", "MultiHeadAttention"), ("Normalization3d", "Normalization3d"), ("Pooling", "Pooling"), ("Pooling3d", "Pooling3d"), ("Recurrent", "Recurrent"),
    ("Scaling2d", "Scaling<2>"), ("Scaling3d", "Scaling<3>"), ("Scaling4d", "Scaling<4>"), ("Unscaling", "Unscaling")])
FAMILIES = OrderedDict([
    ("Dataset", ["Dataset", "ImageDataset", "LanguageDataset", "TimeSeriesDataset"]),
    ("NeuralNetwork", ["NeuralNetwork", "ApproximationNetwork", "ClassificationNetwork", "ForecastingNetwork", "AutoAssociationNetwork", "ImageClassificationNetwork", "SimpleResNet", "VGG16", "TextClassificationNetwork", "Transformer"]),
    ("Layer", ["Layer"] + list(LAYER_INSTANCES)),
    ("Loss", ["Loss", "CrossEntropyError2d", "CrossEntropyError3d", "MeanSquaredError", "MinkowskiError", "NormalizedSquaredError", "WeightedSquaredError"]),
    ("Optimizer", ["Optimizer", "AdaptiveMomentEstimation", "LevenbergMarquardtAlgorithm", "QuasiNewtonMethod", "StochasticGradientDescent"]),
    ("InputsSelection", ["InputsSelection", "GeneticAlgorithm", "GrowingInputs"]),
    ("NeuronSelection", ["NeuronSelection", "GrowingNeurons"]),
    ("TrainingStrategy", ["TrainingStrategy"]), ("TestingAnalysis", ["TestingAnalysis"]), ("ModelSelection", ["ModelSelection"]),
    ("ResponseOptimization", ["ResponseOptimization"]), ("ModelExpression", ["ModelExpression"]), ("KMeans", ["KMeans"]),
])
def ynm(n):
    """the y-- name of a method: snake_case, so OpenNN's proper names (Tukey, Minkowski) are written in lower case"""
    return n.lower() if re.search(r"[A-Z]", n) else n
def api_name(y):  # the parsed class a y-- class takes its declarations from
    if y in LAYER_INSTANCES:
        return re.sub(r"<\d>", "", LAYER_INSTANCES[y])
    return y
def cpp_name(y):
    return "opennn::" + LAYER_INSTANCES.get(y, y)
def Q(name):
    return "opennn::" + name
ROOT_OF, OBJ = {}, []
for root, members in FAMILIES.items():
    for mbr in members:
        ROOT_OF[mbr] = root; OBJ.append(mbr)
def parent_of(y):
    if y in LAYER_INSTANCES: return "Layer"
    base = CLASSES[api_name(y)]["base"]
    return base if base in ROOT_OF else None
# structs that travel as dicts
DICTS = ["Descriptives", "BoxPlot", "Histogram", "Correlation", "TrainingResults", "InputsSelectionResults", "NeuronsSelectionResults", "Variable",
         "TestingAnalysis::GoodnessOfFitAnalysis", "TestingAnalysis::RocAnalysis", "TestingAnalysis::KolmogorovSmirnovResults", "TestingAnalysis::BinaryClassificationRates",
         "ResponseOptimization::Condition"]
FREE_HEADERS = {"statistics.h": "statistics", "correlations.h": "correlations", "scaling.h": "scaling", "image_utilities.h": "images", "random_utilities.h": "random"}
SKIP_CLASSES = {  # class -> why it is not bound
    "Batch": "internal: one batch of the training loop", "ForwardPropagation": "internal: training loop state", "NeuralNetworkBackPropagation": "internal: training loop state",
    "NeuralNetworkBackPropagationLM": "internal: training loop state", "BackPropagation": "internal: training loop state", "BackPropagationLM": "internal: training loop state",
    "LayerForwardPropagation": "internal: training loop state", "LayerBackPropagation": "internal: training loop state", "LayerBackPropagationLM": "internal: training loop state",
    "OptimizerData": "internal: optimizer state between epochs", "AdaptiveMomentEstimationData": "internal: optimizer state", "LevenbergMarquardtAlgorithmData": "internal: optimizer state",
    "QuasiNewtonMethodData": "internal: optimizer state", "StochasticGradientDescentData": "internal: optimizer state", "Triplet": "internal: line search of QuasiNewtonMethod",
    "ThreadSafeQueue": "internal helper", "Shape": "travels as list[int]", "TensorView": "internal: views into raw buffers", "Device": "internal: thread pool",
    "VariableType": "enum, travels as str", "ResponseOptimization::FormulaConstraint": "internal: set through set_formula_constraint",
    "ResponseOptimization::Domain": "internal: search domain", "ResponseOptimization::Objectives": "internal: objective bookkeeping",
}
SKIP_METHODS = {  # name -> reason, for every class
    "from_XML": "XML plumbing: use save and load", "to_XML": "XML plumbing: use save and load", "write_regularization_XML": "XML plumbing", "regularization_from_XML": "XML plumbing",
    "forward_propagate": "internal training step", "back_propagate": "internal training step", "insert_squared_errors_Jacobian_lm": "internal training step",
    "add_gradients": "internal training step", "free": "CUDA", "train_cuda": "CUDA", "get_parameter_views": "internal: raw buffers",
    "get_layer_parameter_views": "internal: raw buffers", "reference_all_layers": "internal", "update_parameters": "internal training step",
    "calculate_layers_error_gradient": "internal training step", "add_regularization_gradient": "internal training step", "add_regularization_to_gradients": "internal training step",
    "calculate_output_gradients": "internal training step", "calculate_binary_output_gradients": "internal training step", "calculate_multiple_output_gradients": "internal training step",
    "calculate_layers_squared_errors_jacobian": "internal training step", "preprocess_inputs": "internal", "calculate_convolutions": "internal",
    "calculate_projection": "internal", "calculate_projection_gradient": "internal", "apply_causal_mask": "internal", "apply_key_padding_mask": "internal",
    "set_descriptor": "CUDA", "use_convolutions": "internal", "normalization": "internal", "if": "parse artefact", "for": "parse artefact", "constexpr": "parse artefact",
    "read_xml_index": "XML plumbing", "string_to_shape": "XML plumbing", "FirstChildElement": "XML plumbing", "CloseElement": "XML plumbing", "accumulate": "parse artefact",
    "read_xml_string": "XML plumbing", "forward_propagate_max_pooling": "internal", "forward_propagate_average_pooling": "internal",
    "back_propagate_max_pooling": "internal", "back_propagate_average_pooling": "internal", "fill_gaps": "internal", "fill_inputs": "internal", "fill_targets": "internal", "fill_decoder": "internal",
    "get_batches": "internal: batches of the training loop", "infer_column_types": "internal step of read_csv", "infer_dataset_date_format": "internal step of read_csv",
    "read_data_file_preview": "internal step of read_csv", "check_separators": "internal step of read_csv", "split_samples": "internal",
    "calculate_inverse_hessian": "internal step", "calculate_learning_rate": "internal step", "calculate_bracketing_triplet": "internal step", "calculate_directional_point": "internal step",
    "write_time": "internal formatting", "get_workspace_views": "internal", "get_gradient_views": "internal", "copy_positional_encoding_device": "CUDA", "get_parameter_views_device": "CUDA",
    "linear_projection_cuda": "CUDA", "print_parameters_cuda": "CUDA", "matrix_map": "parse artefact", "setZero": "parse artefact", "rows": "parse artefact", "size": "parse artefact",
    "get": "parse artefact", "inputs": "parse artefact", "output_gradients": "parse artefact", "insert": "parse artefact", "empty": "parse artefact", "str": "parse artefact", "cudnnSetTensor4dDescriptor": "CUDA",
}

# preconditions OpenNN does not check itself: "Class.method" -> [(argument, kind)]. Without them a bad index reads
# or writes outside OpenNN's arrays.
CHECKS = {
    "Dataset.get_sample_role": [(0, "sample")], "Dataset.get_variable_type": [(0, "variable")], "Dataset.get_variable_types": [(0, "variables")],
    "Dataset.get_variable_index": [(0, "column")], "Dataset.get_feature_indices": [(0, "variable")],
    "Dataset.get_data_from_indices": [(0, "samples"), (1, "columns")], "Dataset.get_sample_data": [(0, "sample"), (1, "columns")],
    "Dataset.get_sample_input_data": [(0, "sample")], "Dataset.get_sample_target_data": [(0, "sample")], "Dataset.get_sample": [(0, "sample")],
    "Dataset.get_variable_data": [(0, "variable"), (1, "samples")], "Dataset.get_sample_category": [(0, "sample"), (1, "variable")],
    "Dataset.set_sample_role": [(0, "sample")], "Dataset.set_sample_roles": [(0, "samples")], "Dataset.set_variable_indices": [(0, "variables"), (1, "variables")],
    "Dataset.set_variable_role": [(0, "variable")], "Dataset.set_variable_type": [(0, "variable")], "Dataset.set_variables_number": [(0, "nonneg")],
    "Dataset.is_sample_used": [(0, "sample")], "Dataset.calculate_variable_descriptives_categories": [(0, "variable")], "Dataset.calculate_used_negatives": [(0, "column")],
    "Dataset.calculate_negatives": [(0, "column")], "Dataset.calculate_variable_distributions": [(0, "positive")], "Dataset.set_data_integer": [(0, "positive")],
    "Dataset.has_nan_row": [(0, "sample")], "Dataset.set_variable_names": [(0, "count_variables")], "Dataset.set_variable_roles": [(0, "count_variables_list")],
    "Dataset.set_variable_scalers": [(0, "count_variables_list")], "Dataset.set_feature_names": [(0, "count_columns")],
    "TimeSeriesDataset.set_time_variable_index": [(0, "variable")], "TimeSeriesDataset.set_past_time_steps": [(0, "nonneg")], "TimeSeriesDataset.set_future_time_steps": [(0, "nonneg")],
    "TimeSeriesDataset.calculate_autocorrelations": [(0, "nonneg")], "TimeSeriesDataset.calculate_cross_correlations": [(0, "nonneg")], "TimeSeriesDataset.calculate_cross_correlations_spearman": [(0, "nonneg")],
    "NeuralNetwork.add_layer": [(1, "layers")], "NeuralNetwork.get_layer": [(0, "layer")], "NeuralNetwork.set_layer_input_indices": [(0, "layer"), (1, "layers")],
    "NeuralNetwork.set_layers_number": [(0, "nonneg")], "NeuralNetwork.calculate_outputs": [(0, "inputs")], "NeuralNetwork.calculate_directional_inputs": [(0, "input"), (1, "input_vector"), (4, "positive")],
    "NeuralNetwork.set_input_names": [(0, "count_inputs")], "NeuralNetwork.set_output_names": [(0, "count_outputs")], "NeuralNetwork.set_parameters": [(0, "count_parameters")],
    "TestingAnalysis.set_batch_size": [(0, "positive")], "TestingAnalysis.calculate_error_data_histograms": [(0, "positive")], "TestingAnalysis.calculate_maximal_errors": [(0, "nonneg")],
    "TestingAnalysis.calculate_output_histogram": [(1, "positive")], "TestingAnalysis.calculate_true_positive_samples": [(2, "rows0")], "TestingAnalysis.calculate_false_positive_samples": [(2, "rows0")],
    "TestingAnalysis.calculate_false_negative_samples": [(2, "rows0")], "TestingAnalysis.calculate_true_negative_samples": [(2, "rows0")], "TestingAnalysis.calculate_multiple_classification_rates": [(2, "rows0")],
    "TestingAnalysis.calculate_error_autocorrelation": [(0, "nonneg")], "TestingAnalysis.calculate_inputs_errors_cross_correlation": [(0, "nonneg")],
    "GeneticAlgorithm.set_minimum_inputs_number": [(0, "positive")], "GeneticAlgorithm.set_maximum_inputs_number": [(0, "positive")], "GeneticAlgorithm.set_individuals_number": [(0, "positive")],
    "GeneticAlgorithm.set_elitism_size": [(0, "nonneg")], "KMeans.elbow_method": [(1, "positive")], "KMeans.set_cluster_number": [(0, "positive")],
    "Scaling.get_descriptives": [(0, "descriptives")], "Unscaling.set": [(0, "nonneg")], "Bounding.get_lower_bound": [(0, "bound")], "Bounding.get_upper_bound": [(0, "bound")],
    "Bounding.set_lower_bound": [(0, "bound")], "Bounding.set_upper_bound": [(0, "bound")], "Dense.get_total_rows": [(0, "nonneg")],
}
# declared in OpenNN 8.0.1's headers but defined nowhere in the library (found by the post-build symbol check)
UNDEFINED = {("asymmetry", ("VectorR",)), ("kurtosis", ("VectorR",)), ("standard_deviation", ("VectorR", "Index")), ("histogram", ("VectorI", "Index")),
             ("mean", ("MatrixR", "vector<Index>")), ("median", ("MatrixR", "vector<Index>")), ("total_frequencies", ("vector<Histogram>",)),
             ("column_maximums", ("Tensor2", "vector<Index>", "vector<Index>")), ("column_minimums", ("Tensor2", "vector<Index>", "vector<Index>")),
             ("ResponseOptimization.assemble_results", ("MatrixR", "MatrixR"))}

CHECK_CODE = {  # kind -> C++ (a: Args, self, i: the argument)
    "sample": "checkIndex(a, %d, self->get_samples_number(), \"sample\");", "samples": "checkIndices(a, %d, self->get_samples_number(), \"sample\");",
    "variable": "checkIndex(a, %d, self->get_variables_number(), \"variable\");", "variables": "checkIndices(a, %d, self->get_variables_number(), \"variable\");",
    "column": "checkIndex(a, %d, self->get_data().cols(), \"column\");", "columns": "checkIndices(a, %d, self->get_data().cols(), \"column\");",
    "layer": "checkIndex(a, %d, self->get_layers_number(), \"layer\");", "layers": "checkIndices(a, %d, self->get_layers_number(), \"layer\");",
    "input": "checkIndex(a, %d, self->get_inputs_number(), \"input\");", "input_vector": "checkCount(a, %d, self->get_inputs_number(), \"inputs\");",
    "positive": "checkAtLeast(a, %d, 1);", "nonneg": "checkAtLeast(a, %d, 0);", "rows0": "checkIndices(a, %d, (Index)elementsOf(a.v(0), a).size(), \"row\");",
    "descriptives": "checkIndex(a, %d, (Index)self->get_descriptives().size(), \"descriptive\");", "bound": "checkIndex(a, %d, (Index)self->get_lower_bounds().size(), \"bound\");",
    "inputs": "checkInputs(a, %d, self->get_input_shape());", "count_variables": "checkCount(a, %d, self->get_variables_number(), \"names\");",
    "count_variables_list": "if (a.v(%d).type == ValueType::LIST) checkCount(a, %d, self->get_variables_number(), \"entries\");", "count_columns": "checkCount(a, %d, self->get_data().cols(), \"names\");",
    "count_inputs": "checkCount(a, %d, self->get_inputs_number(), \"names\");", "count_outputs": "checkCount(a, %d, self->get_outputs_number(), \"names\");",
    "count_parameters": "checkCount(a, %d, self->get_parameters_number(), \"parameters\");",
}

# --------------------------------------------------------------------------------------------- types
def split_top_types(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<(": depth += 1
        elif ch in ">)": depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip(): parts.append(cur)
    return parts

def strip_cv(t):
    """outer const and & only: a callback type keeps the const of its own parameters"""
    t = t.strip()
    while True:
        old = t
        t = re.sub(r"^const\s+", "", t).strip()
        t = re.sub(r"\s*\bconst$", "", t).strip()
        while t.endswith("&"): t = t[:-1].strip()
        if t == old: break
    return t
def enum_key(t, cls):
    if t in ENUMS: return t
    if cls and (cls + "::" + t) in ENUMS: return cls + "::" + t
    base = cls
    while base and base in CLASSES:
        if base + "::" + t in ENUMS: return base + "::" + t
        base = CLASSES[base]["base"]
    for k in ENUMS:
        if k.endswith("::" + t): return k
    return None
def dict_key(t, cls):
    if t in DICTS: return t
    if cls and cls + "::" + t in DICTS: return cls + "::" + t
    for k in DICTS:
        if k.endswith("::" + t): return k
    return None
def obj_of(t):
    """bound class behind a pointer / reference / unique_ptr type"""
    t = strip_cv(t)
    m = re.match(r"^unique_ptr<(.+)>$", t)
    owned = bool(m)
    if m: t = strip_cv(m.group(1))
    ptr = t.endswith("*")
    t = strip_cv(t.rstrip("*"))
    if t in ROOT_OF: return t, ptr, owned
    return None, ptr, owned

SCAL = {"Index": "int", "int": "int", "long": "int", "size_t": "int", "uint8_t": "int", "Index const": "int", "type": "float", "float": "float", "double": "float",
        "bool": "bool", "time_t": "int", "long long": "int", "string": "str", "string_view": "str", "filesystem::path": "str", "char": "str"}
def nest(elem, n):
    return "list[" * n + elem + "]" * n
def dict_type(d):
    """the type of a struct that travels as a dict: str keys, the kinds of its fields as values"""
    outer = d.split("::")[0]
    kinds = []
    for f in CLASSES[d]["fields"]:
        if not field_ok(f, outer): continue
        sv = STR_FIELDS.get((d, f["name"]))
        yt = sv or ytype(f["type"], outer)[0]
        # enum members travel as plain ints inside a dict, and a union of several enums cannot tell them apart natively
        if yt and yt[0].isupper() and "[" not in yt: yt = "int"
        if yt not in kinds: kinds.append(yt)
    return "dict[str, %s]" % " | ".join(kinds)
def ytype(cpp, cls, ret=False):
    """C++ type -> (y-- type, None) or (None, reason)"""
    t = strip_cv(cpp)
    if t == "void": return "None", None
    if t in SCAL: return SCAL[t], None
    if t in ("VectorR", "Tensor1", "Tensor<type,1>", "vector<type>", "vector<float>", "vector<double>"): return "list[float]", None
    if t in ("VectorI", "Tensor<Index,1>", "vector<Index>", "vector<int>", "vector<size_t>", "Shape"): return "list[int]", None
    if t in ("VectorB", "Tensor<bool,1>", "vector<bool>"): return "list[bool]", None
    if t in ("MatrixR", "Tensor2", "Tensor<type,2>"): return "list[list[float]]", None
    if t in ("MatrixI", "Tensor<Index,2>"): return "list[list[int]]", None
    if t in ("MatrixB", "Tensor<bool,2>"): return "list[list[bool]]", None
    if t in ("Tensor3", "Tensor<type,3>", "TensorMap3"): return nest("float", 3), None
    if t in ("Tensor4", "Tensor<type,4>", "TensorMap4"): return nest("float", 4), None
    if t in ("Tensor5", "Tensor<type,5>"): return nest("float", 5), None
    if t in ("Tensor<string,1>",): return "list[str]", None
    e = enum_key(t, cls)
    if e: return ENUM_YNAME[e], None
    d = dict_key(t, cls)
    if d: return dict_type(d), None
    o, ptr, owned = obj_of(cpp)
    if o: return o, None
    m = re.match(r"^vector<(.+)>$", t)
    if m:
        inner, why = ytype(m.group(1), cls, ret)
        return ("list[%s]" % inner, None) if inner else (None, why)
    m = re.match(r"^Tensor<(\w+),(\d)>$", t)
    if m:
        inner, why = ytype(m.group(1), cls, ret)
        return (nest(inner, int(m.group(2))), None) if inner else (None, why)
    m = re.match(r"^array<(.+),(\d+)>$", t)
    if m:
        inner, why = ytype(m.group(1), cls, ret)
        return ("list[%s]" % inner, None) if inner else (None, why)
    m = re.match(r"^pair<(.+)>$", t)
    if m:
        parts = re.split(r",(?![^<]*>)", m.group(1))
        kinds = []
        for p in parts:
            yt, why = ytype(p, cls, ret)
            if not yt: return None, why
            if yt not in kinds: kinds.append(yt)
        return "list[%s]" % " | ".join(kinds), None
    m = re.match(r"^function<(.+?)\((.*)\)>$", t)
    if m:  # a y-- function called back by OpenNN on the program's thread
        tys = []
        for part in [m.group(1)] + ([x for x in split_top_types(m.group(2))] if m.group(2) else []):
            yt, why = ytype(part, cls, ret)
            if not yt: return None, "callback with " + why
            tys.append(yt)
        return "function[(%s) -> %s]" % (", ".join(tys[1:]), tys[0]), None
    m = re.match(r"^(?:map|unordered_map)<string,(.+)>$", t)
    if m:
        inner, why = ytype(m.group(1), cls, ret)
        return ("dict[str, %s]" % inner, None) if inner else (None, why)
    if re.match(r"^optional<", t):
        inner, why = ytype(t[9:-1], cls, ret)
        return (inner + " | None", None) if inner else (None, why)
    for bad, why in (("XML", "XML plumbing"), ("Propagation", "internal training state"), ("Batch", "internal training state"), ("TensorView", "raw buffer views"),
                     ("type*", "raw buffer"), ("Index*", "raw buffer"), ("function<", "C++ callback"), ("Cuda", "CUDA"), ("cudnn", "CUDA"), ("ThreadPool", "internal thread pool"),
                     ("initializer_list", "C++ initializer list"), ("Triplet", "internal line search"), ("OptimizerData", "internal optimizer state"), ("Data&", "internal optimizer state"),
                     ("CompiledFormula", "internal formula"), ("Domain", "internal search domain"), ("Objectives", "internal objectives"), ("ostream", "C++ stream"),
                     ("Selection&", "internal"), ("Map", "raw buffer views")):
        if bad in t: return None, why + " (" + t + ")"
    return None, "type not mapped: " + t

DOCS = {}
for line in open(sys.argv[2]):
    line = line.rstrip("\n")
    if not line.strip() or line.startswith("#"): continue
    key, _, doc = line.partition(" | ")
    DOCS[key.strip()] = doc.strip()

def auto_doc(name, ret):
    words = name.replace("_", " ").strip()
    for p, f in (("get ", "The %s."), ("set ", "Set the %s."), ("calculate ", "Calculate the %s."), ("is ", "True when it is %s."), ("has ", "True when it has %s."),
                 ("count ", "Count the %s."), ("print ", "Print the %s on the console."), ("save ", "Save the %s."), ("load ", "Load the %s."), ("write ", "The %s, as text."),
                 ("perform ", "Perform the %s."), ("unuse ", "Mark as unused: %s."), ("impute ", "Fill in missing values: %s."), ("scale ", "Scale the %s."), ("unscale ", "Undo the scaling of the %s.")):
        if words.startswith(p):
            return f % words[len(p):]
    return words[0].upper() + words[1:] + "."

PARAM_NAMES = {"int": "n", "float": "value", "bool": "flag", "str": "text", "list[int]": "indices", "list[str]": "names", "list[float]": "values",
               "list[list[float]]": "matrix", "dict": "info", "list": "data"}

# --------------------------------------------------------------------------------------------- the model of one bound callable
# ---- parameter names. OpenNN's headers name only a fifth of the parameters; the rest are named from what the call does.
# FIXED: (class or None, method) -> names of all parameters, for calls the rules cannot name
FIXED = {
    (None, "minimum"): ["values", "indices"], (None, "maximum"): ["values", "indices"], (None, "mean"): ["values", "row_indices", "column_indices"],
    (None, "median"): ["values", "row_indices", "column_indices"], (None, "variance"): ["values", "indices"], (None, "quartiles"): ["values", "indices"],
    (None, "box_plot"): ["values", "indices"], (None, "descriptives"): ["matrix", "row_indices", "column_indices"], (None, "histogram"): ["values", "bins"],
    (None, "histogram_centered"): ["values", "center", "bins"], (None, "histograms"): ["matrix", "bins"], (None, "minimal_indices"): ["values", "count"],
    (None, "maximal_indices"): ["values", "count"], (None, "linear_correlation"): ["x", "y"], (None, "logarithmic_correlation"): ["x", "y"],
    (None, "exponential_correlation"): ["x", "y"], (None, "power_correlation"): ["x", "y"], (None, "logistic_correlation_vector_vector"): ["x", "y"],
    (None, "logistic_correlation_vector_matrix"): ["x", "y"], (None, "logistic_correlation_matrix_vector"): ["x", "y"],
    (None, "logistic_correlation_matrix_matrix"): ["x", "y"], (None, "point_biserial_correlation"): ["continuous", "binary"],
    (None, "eta_squared_correlation"): ["continuous", "categorical"], (None, "correlation"): ["x", "y"], (None, "linear_correlation_spearman"): ["x", "y"],
    (None, "logistic_correlation_vector_vector_spearman"): ["x", "y"], (None, "correlation_spearman"): ["x", "y"],
    (None, "confidence_interval_z_correlation"): ["z", "samples_number"], (None, "autocorrelations"): ["values", "maximum_lag"],
    (None, "cross_correlations"): ["x", "y", "maximum_lag"], (None, "get_correlation_values"): ["correlations"],
    (None, "scale_mean_standard_deviation"): ["matrix", "column", "descriptives"], (None, "scale_standard_deviation"): ["matrix", "column", "descriptives"],
    (None, "scale_minimum_maximum"): ["matrix", "column", "descriptives", "minimum", "maximum"], (None, "scale_logarithmic"): ["matrix", "column"],
    (None, "scale_mean_standard_deviation_3d"): ["data", "column", "descriptives"], (None, "scale_standard_deviation_3d"): ["data", "column", "descriptives"],
    (None, "scale_minimum_maximum_3d"): ["data", "column", "descriptives", "minimum", "maximum"], (None, "scale_logarithmic_3d"): ["data", "column"],
    (None, "unscale_minimum_maximum"): ["matrix", "column", "descriptives", "minimum", "maximum"], (None, "unscale_mean_standard_deviation"): ["matrix", "column", "descriptives"],
    (None, "unscale_standard_deviation"): ["matrix", "column", "descriptives"], (None, "unscale_logarithmic"): ["matrix", "column"],
    (None, "unscale_image_minimum_maximum"): ["matrix", "column"], (None, "load_image"): ["path"], (None, "resize_image"): ["image", "width", "height"],
    (None, "reflect_image_x"): ["image"], (None, "reflect_image_y"): ["image"], (None, "rotate_image"): ["image", "result", "angle"],
    (None, "translate_image_x"): ["image", "result", "shift"], (None, "translate_image_y"): ["image", "result", "shift"], (None, "set_seed"): ["seed"],
    (None, "random_uniform"): ["minimum", "maximum"], (None, "random_normal"): ["mean", "standard_deviation"], (None, "random_integer"): ["minimum", "maximum"],
    (None, "random_bool"): ["probability"], (None, "set_random_uniform"): ["values", "minimum", "maximum"], (None, "set_random_integer"): ["matrix", "minimum", "maximum"],
    (None, "shuffle"): ["values"], (None, "shuffle_vector_blocks"): ["values", "block_size"], (None, "get_random_element"): ["values"],
    ("TestingAnalysis", "calculate_directional_inputs"): ["input_index", "direction", "minimum", "maximum", "points_number"],
    ("NeuralNetwork", "calculate_directional_inputs"): ["input_index", "direction", "minimum", "maximum", "points_number"],
    (None, "calculate_directional_inputs"): ["input_index", "direction", "minimum", "maximum", "points_number"],
    (None, "set_min_max_range"): ["minimum", "maximum"], (None, "set_weights"): ["positives", "negatives"],
    (None, "set_lower_bound"): ["index", "value"], (None, "set_upper_bound"): ["index", "value"], (None, "set_pool_size"): ["height", "width"],
    (None, "get_sample_category"): ["sample", "variable"], (None, "calculate_negatives"): ["target", "sample_role"],
    (None, "set_sample_role"): ["sample", "role"], (None, "set_variable_role"): ["variable", "role"], (None, "set_variable_type"): ["variable", "type"],
    (None, "set_layer_input_indices"): ["layer", "input_layers"], (None, "add_layer"): ["layer", "input_layers"], (None, "find_input_index"): ["input_layers", "layer"],
    (None, "set_shape"): ["role", "shape"], (None, "set_variable_indices"): ["inputs", "targets"], (None, "get_data_from_indices"): ["samples", "variables"],
    (None, "get_sample_data"): ["sample", "variables"], (None, "get_variable_data"): ["variable", "samples"], (None, "unscale_features"): ["role", "descriptives"],
    (None, "get_data"): ["sample_role", "variable_role"], (None, "calculate_means"): ["sample_role", "variable_role"],
    (None, "split_samples"): ["indices", "count"], (None, "create_vocabulary"): ["documents", "vocabulary"], (None, "get_expression"): ["input_names", "output_names"],
    (None, "filter_data"): ["minimums", "maximums"], (None, "calculate_determination"): ["targets", "outputs"], (None, "cross"): ["parent", "other_parent"],
    (None, "calculate_normalization_coefficient"): ["targets", "targets_mean"], (None, "calculate_weighted_squared_error"): ["targets", "outputs", "weights"],
    (None, "calculate_cross_entropy_error_3d"): ["targets", "outputs"], (None, "calculate_masked_accuracy"): ["targets", "outputs"],
    (None, "calculate_output_histogram"): ["outputs", "bins"], (None, "elbow_method"): ["data", "maximum_clusters"], (None, "calculate_outputs"): ["inputs"],
    (None, "save_outputs"): ["outputs", "path"], (None, "calculate_text_outputs"): ["texts"], (None, "calculate_minkowski_error"): ["targets", "outputs", "exponent"],
    (None, "calculate_confusion"): ["targets", "outputs", "threshold"], (None, "calculate_confusion_binary_classification"): ["targets", "outputs", "threshold"],
    (None, "set_descriptives"): ["descriptives"], (None, "get_descriptives"): ["index"], (None, "calculate_true_positive_samples"): ["targets", "outputs", "testing_indices", "threshold"],
    (None, "calculate_false_positive_samples"): ["targets", "outputs", "testing_indices", "threshold"], (None, "calculate_true_negative_samples"): ["targets", "outputs", "testing_indices", "threshold"],
    (None, "calculate_false_negative_samples"): ["targets", "outputs", "testing_indices", "threshold"], (None, "calculate_multiple_classification_rates"): ["targets", "outputs", "testing_indices"],
    (None, "calculate_well_classified_samples"): ["targets", "outputs", "labels"], (None, "calculate_misclassified_samples"): ["targets", "outputs", "labels"],
    (None, "save_well_classified_samples"): ["targets", "outputs", "labels", "path"], (None, "save_misclassified_samples"): ["targets", "outputs", "labels", "path"],
    (None, "save_well_classified_samples_statistics"): ["targets", "outputs", "labels", "path"], (None, "save_misclassified_samples_statistics"): ["targets", "outputs", "labels", "path"],
    (None, "save_well_classified_samples_probability_histogram"): ["targets", "outputs", "labels", "path"], (None, "save_misclassified_samples_probability_histogram"): ["targets", "outputs", "labels", "path"],
    (None, "calculate_absolute_errors_descriptives"): ["targets", "outputs"], (None, "calculate_percentage_errors_descriptives"): ["targets", "outputs"],
    (None, "calculate_errors"): ["targets", "outputs"], (None, "calculate_normalized_squared_error"): ["targets", "outputs"], (None, "calculate_cross_entropy_error"): ["targets", "outputs"],
    (None, "calculate_confusion_multiple_classification"): ["targets", "outputs"], (None, "calculate_positives_negatives_rate"): ["targets", "outputs"],
    (None, "calculate_roc_curve"): ["targets", "outputs"], (None, "calculate_area_under_curve_confidence_limit"): ["targets", "outputs"],
    (None, "calculate_cumulative_gain"): ["targets", "outputs"], (None, "calculate_negative_cumulative_gain"): ["targets", "outputs"], (None, "calculate_maximum_gain"): ["targets", "outputs"],
    ("Dataset", "__construct__"): ["samples_number_or_path", "input_shape_or_separator", "target_shape_or_has_header", "has_sample_ids", "codification"],
    ("Dataset", "set"): ["samples_number_or_path", "input_shape_or_separator", "target_shape_or_has_header", "has_sample_ids", "codification"],
    ("TimeSeriesDataset", "__construct__"): ["samples_number_or_path", "input_shape_or_separator", "target_shape_or_has_header", "has_sample_ids", "codification"],
    ("ImageDataset", "__construct__"): ["samples_number_or_path", "input_shape", "target_shape"],
    ("LanguageDataset", "__construct__"): ["path_or_samples_number", "input_sequence_length", "input_vocabulary_size"],
    ("KMeans", "__construct__"): ["clusters_number", "maximum_iterations"],
    ("Bounding", "__construct__"): ["input_shape", "label"], ("Bounding", "set"): ["input_shape", "label"],
    ("Unscaling", "__construct__"): ["input_shape", "label"], ("Unscaling", "set"): ["neurons_number", "label"],
    ("Normalization3d", "__construct__"): ["input_shape", "label"], ("Normalization3d", "set"): ["sequence_length", "embedding_dimension", "label"],
    ("Embedding", "__construct__"): ["input_shape", "embedding_dimension", "label"], ("Embedding", "set"): ["vocabulary_size", "sequence_length", "embedding_dimension", "label"],
    ("MultiHeadAttention", "__construct__"): ["query_shape", "source_shape_or_heads_number", "heads_number_or_label", "label"],
    ("MultiHeadAttention", "set"): ["query_sequence_length", "source_sequence_length", "embedding_dimension", "heads_number", "use_causal_mask", "label"],
    ("Pooling", "__construct__"): ["input_shape", "pool_shape", "stride_shape", "padding_shape", "pooling_method", "label"],
    ("Pooling", "set"): ["input_shape", "pool_shape", "stride_shape", "padding_shape", "pooling_method", "label"],
    ("Pooling3d", "__construct__"): ["input_shape", "pooling_method", "label"], ("Pooling3d", "set"): ["input_shape", "pooling_method", "label"],
    ("Convolutional", "__construct__"): ["input_shape", "kernel_shape", "activation_function", "stride_shape", "convolution_type", "batch_normalization", "label"],
    ("Convolutional", "set"): ["input_shape", "kernel_shape", "activation_function", "stride_shape", "convolution_type", "batch_normalization", "label"],
    ("Recurrent", "__construct__"): ["input_shape", "output_shape"], ("Recurrent", "set"): ["input_shape", "output_shape"],
    ("Transformer", "__construct__"): ["input_sequence_length", "decoder_sequence_length", "input_vocabulary_size", "output_vocabulary_size", "embedding_dimension", "heads_number", "feed_forward_dimension", "layers_number"],
    ("Transformer", "set"): ["input_sequence_length", "decoder_sequence_length", "input_vocabulary_size", "output_vocabulary_size", "embedding_dimension", "heads_number", "feed_forward_dimension", "layers_number"],
    (None, "calculate_autocorrelations"): ["maximum_lag"], (None, "calculate_cross_correlations"): ["maximum_lag"], (None, "calculate_cross_correlations_spearman"): ["maximum_lag"],
    (None, "calculate_error_autocorrelation"): ["maximum_lag"], (None, "calculate_inputs_errors_cross_correlation"): ["maximum_lag"],
    (None, "calculate_binary_classification_rates"): ["threshold"], (None, "calculate_binary_classification_tests"): ["threshold"], (None, "calculate_multilabel_confusion"): ["threshold"],
    (None, "calculate_Tukey_outliers"): ["cleaning_parameter"], (None, "replace_Tukey_outliers_with_NaN"): ["cleaning_parameter"], (None, "unuse_Tukey_outliers"): ["cleaning_parameter"],
    (None, "unuse_collinear_variables"): ["maximum_correlation"], (None, "unuse_uncorrelated_variables"): ["minimum_correlation"],
    (None, "calculate_error_data_histograms"): ["bins"], (None, "calculate_maximal_errors"): ["count"], (None, "calculate_variable_distributions"): ["bins"],
    (None, "calculate_used_negatives"): ["target"], (None, "calculate_variable_descriptives_categories"): ["variable"], (None, "calculate_Minkowski_error"): ["targets", "outputs", "exponent"],
    (None, "get_feature_indices"): ["role"], (None, "get_layer"): ["layer"], (None, "get_variable_index"): ["variable"], (None, "get_layer_index"): ["name"], (None, "get_first"): ["name"],
    (None, "has"): ["name"], (None, "validate_name"): ["name"], (None, "get_layers_number"): ["type"], (None, "get_lower_bound"): ["index"], (None, "get_upper_bound"): ["index"],
    (None, "get_sample"): ["sample"], (None, "get_sample_input_data"): ["sample"], (None, "get_sample_target_data"): ["sample"], (None, "get_sample_role"): ["sample"],
    (None, "has_nan_row"): ["row"], (None, "is_sample_used"): ["sample"], (None, "get_targets_and_outputs"): ["role"],
    (None, "r_correlation_to_z_correlation"): ["r"], (None, "z_correlation_to_r_correlation"): ["z"], (None, "set_selection"): ["selection"], (None, "set_fitness"): ["fitness"],
    (None, "set_population"): ["population"], (None, "set_centers_random"): ["data"], (None, "set_data"): ["data"], (None, "shuffle"): ["values"], (None, "get_variable_indices"): ["selection"],
    (None, "get_variable_types"): ["variables"], (None, "write_stopping_condition"): ["results"], (None, "set_variable_types"): ["type"],
    (None, "calculate_area_under_curve"): ["roc_curve"], (None, "calculate_optimal_threshold"): ["roc_curve"], (None, "calculate_lift_chart"): ["cumulative_gain"],
}
GENERIC = {"n", "value", "text", "data", "matrix", "indices", "values", "flag", "arg", "info", "v"}
def guess_name(name, cpp, y, method, i, count, cls):
    """the name of a parameter: the header's (without 'new_'), else from the call"""
    if name == "v": return "values"
    if name:
        return name[4:] if name.startswith("new_") and len(name) > 4 else name
    fixed = FIXED.get((cls, method)) or FIXED.get((None, method))
    if fixed and i < len(fixed) and len(fixed) >= count: return fixed[i]
    t = strip_cv(cpp)
    base = method[4:] if method.startswith("set_") else None
    if "filesystem::path" in t: return "path"
    if t == "vector<Variable>": return "variables"
    if t in ("MatrixR", "Tensor2") and method.startswith(("calculate_", "save_")): return ("targets", "outputs")[min(i, 1)] if count > 1 else "outputs"
    if count == 1 and base and method not in ("set_data", "set_centers_random", "set_population", "set_selection", "set_fitness"):
        return usnake(base).lower()
    return None
class Overload:
    def __init__(self, owner, decl, ctor=False):
        self.owner, self.decl, self.ctor = owner, decl, ctor
        self.params, self.ok, self.why = [], True, ""
        cls_ctx = api_name(owner) if owner else None
        for i, p in enumerate(decl["params"]):
            yt, why = ytype(p["type"], cls_ctx)
            if not yt:
                self.ok, self.why = False, "parameter %d: %s" % (i + 1, why); return
            out = p["type"].endswith("&") and not re.search(r"\bconst\b", p["type"]) and not obj_of(p["type"])[0]
            if out and not yt.startswith("list"):
                self.ok, self.why = False, "parameter %d: changes a %s argument in place (only a list can be changed in place in y--)" % (i + 1, yt); return
            vocab, vlist = None, False
            ct = strip_cv(p["type"])
            want = STR_PARAMS.get((cls_ctx, "__construct__" if ctor else decl["name"]), {}).get(i)
            if want and ct in ("string", "string_view"): vocab, yt = want, want
            elif want and ct == "vector<string>": vocab, vlist, yt = want, True, "list[%s]" % want
            self.params.append({"y": yt, "cpp": p["type"], "name": guess_name(p["name"], p["type"], yt, "__construct__" if ctor else decl["name"], i, len(decl["params"]), cls_ctx), "default": p["default"], "obj": obj_of(p["type"]), "out": out, "vocab": vocab, "vlist": vlist})
        if not ctor:
            yt, why = ytype(decl["ret"], cls_ctx, True)
            if not yt:
                self.ok, self.why = False, "result: " + why; return
            self.rvocab = None
            rt = strip_cv(decl["ret"])
            want = STR_RETS.get((cls_ctx, decl["name"]))
            if want and rt in ("string", "string_view", "vector<string>"):
                self.rvocab = (want, rt == "vector<string>")
                yt = "list[%s]" % want if rt == "vector<string>" else want
            self.ret = yt
        self.min = sum(1 for p in self.params if p["default"] is None)

def group(owner, decls, skip, ctor=False):
    """name -> (bound overloads, skipped [(decl, why)])"""
    out = OrderedDict()
    for d in decls:
        name = "__construct__" if ctor else d["name"]
        b, s = out.setdefault(name, ([], []))
        if not ctor and name in skip:
            s.append((d, skip[name])); continue
        if not ctor and (name.endswith("_cuda") or name.endswith("_device") or "Cuda" in name):
            s.append((d, "CUDA")); continue
        key = ((api_name(owner) + "." if owner and api_name(owner) == "ResponseOptimization" else "") + name,
               tuple(strip_cv(p["type"]).replace("Tensor<type,2>", "Tensor2") for p in d["params"]))
        if key in UNDEFINED:
            s.append((d, "declared in OpenNN's header but never defined in the library")); continue
        ov = Overload(owner, d, ctor)
        if ov.ok:
            # the same call twice (a C++ enum and the string that names it): keep the form that takes the enum
            sig = [p["y"] for p in ov.params]
            twin = next((o for o in b if [p["y"] for p in o.params] == sig), None)
            if twin:
                def has_enum(o): return any(enum_key(strip_cv(p["cpp"]), api_name(owner) if owner else None) for p in o.params)
                if has_enum(ov) and not has_enum(twin):
                    b.remove(twin)
                    s.append((twin.decl, "same call as another form that takes the enum"))
                else:
                    s.append((d, "same call as another form")); continue
        (b if ov.ok else s).append(ov if ov.ok else (d, ov.why))
    return out

# --------------------------------------------------------------------------------------------- C++ emission
def cpp_decay(t, cls):
    """the C++ type a parameter value is built as"""
    t = strip_cv(t)
    if t == "string_view": return "string"
    e = enum_key(t, cls)
    if e: return Q(e)
    d = dict_key(t, cls)
    if d: return Q(d)
    return t

class Emitter:
    def __init__(self):
        self.types = OrderedDict()
    def tid(self, y):
        if y not in self.types: self.types[y] = "T%d" % len(self.types)
        return self.types[y]

def default_name(y):
    y0 = y.split(" | ")[0]
    if y0 in PARAM_NAMES: return PARAM_NAMES[y0]
    if y0 in ROOT_OF: return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", y0).lower()
    if y0 in [e[0] for e in ALL_ENUMS]: return usnake(y0).lower()
    if y0.startswith("list[list[list"): return "tensor"
    if y0.startswith("list[list[str"): return "documents"
    if y0.startswith("list[list"): return "matrix"
    if y0.startswith("list[dict"): return "items"
    if y0.startswith("list["): return "values"
    if y0.startswith("dict"): return "info"
    if y0.startswith("function"): return "fn"
    return "value"
def merged_params(ovs):
    n = max(len(o.params) for o in ovs)
    lo = min(o.min for o in ovs)
    params = []
    for i in range(n):
        ys, names = [], []
        for o in ovs:
            if i < len(o.params):
                if o.params[i]["y"] not in ys: ys.append(o.params[i]["y"])
                if o.params[i]["name"]: names.append(o.params[i]["name"])
        name = names[0] if names else default_name(ys[0])
        params.append({"name": name, "y": " | ".join(ys), "opt": i >= lo})
    seen = defaultdict(int)
    for p in params:
        seen[p["name"]] += 1
        if seen[p["name"]] == 2: p["name"] = "other"
        elif seen[p["name"]] > 2: p["name"] += str(seen[p["name"]])
    return params

def forms_suffix(ps, ovs):
    """`.forms({...})` when the overloads differ in their result: one entry per overload, its own parameter types and result
    (names and places are the merged ones), so a strict program gets the result of the form it calls"""
    if len({o.ret for o in ovs}) < 2: return ""
    fs = []
    for o in ovs:
        pp = ", ".join('{"%s%s", "%s"}' % (ps[i]["name"], "?" if i >= o.min else "", q["y"]) for i, q in enumerate(o.params))
        fs.append("{{%s}, %s}" % (pp, json.dumps(o.ret)))
    return ".forms({%s})" % ", ".join(fs)

def call_expr(ov, k, target, cls_ctx, keep, pre=None, post=None):
    args = []
    for i in range(k):
        p = ov.params[i]
        o, ptr, owned = p["obj"]
        if o:
            ccls = cpp_name(o)
            if owned:
                args.append("transfer<%s>(a, %d, \"%s\")" % (Q(ROOT_OF[o]), i, ROOT_OF[o]))
            elif ptr:
                keep.append(i)
                args.append("objArg<%s, %s>(a, %d, true, \"%s\")" % (ccls, Q(ROOT_OF[o]), i, ROOT_OF[o]))
            else:
                keep.append(i)
                args.append("*objArg<%s, %s>(a, %d, false, \"%s\")" % (ccls, Q(ROOT_OF[o]), i, ROOT_OF[o]))
        elif p.get("out") and pre is not None:
            pre.append("auto out%d = fromV<%s>(a.v(%d), a);" % (i, cpp_decay(p["cpp"], cls_ctx), i))
            post.append("writeBack(a, %d, out%d);" % (i, i))
            args.append("out%d" % i)
        elif p.get("vocab"):
            args.append("%s(a, %d, VOC_%s)" % ("vocabListArg" if p["vlist"] else "vocabArg", i, p["vocab"]))
        else:
            args.append("fromV<%s>(a.v(%d), a)" % (cpp_decay(p["cpp"], cls_ctx), i))
    return "%s(%s)" % (target, ", ".join(args))

def emit_dispatch(em, owner_y, name, ovs, mode, cls_ctx):
    """body of the lambda that picks the overload and calls it. mode: method, ctor, function"""
    lines = []
    ovs = sorted(ovs, key=lambda o: (len(o.params), [p["y"] != "int" for p in o.params]))
    for ov in ovs:
        for k in range(ov.min, len(ov.params) + 1):
            conds = ["n == %d" % k]
            for i in range(k):
                p = ov.params[i]
                test = "fits(a.v(%d), %s)" % (i, em.tid(p["y"]))
                if p["obj"][0] and p["obj"][1]:
                    test = "(a.v(%d).type == ValueType::NONE || %s)" % (i, test)
                conds.append(test)
            keep = []
            if mode == "ctor":
                expr = call_expr(ov, k, "new " + cpp_name(owner_y), cls_ctx, keep)
                body = "void *made = own<%s, %s>(%s, \"%s\"); %s return made;" % (cpp_name(owner_y), Q(ROOT_OF[owner_y]), expr, ROOT_OF[owner_y], "".join("keep(a, %d, \"%s\");" % (i, name) for i in keep))
            else:
                target = ("self->" + name) if mode == "method" else ("opennn::" + name)
                pre, post = [], []
                expr = call_expr(ov, k, target, cls_ctx, keep, pre, post)
                keep_pre, keep_post = " ".join(pre), " ".join(post)
                keeps = "".join(" keep(a, %d, \"%s\");" % (i, name) for i in keep)
                transfers = any(p["obj"][2] for p in ov.params[:k])
                if ov.ret == "None":
                    body = "%s %s; %s%s%s return Value::None();" % (keep_pre, expr, keep_post, keeps, " adoptTransfers(a);" if transfers else "")
                else:
                    present = "nullptr"
                    rroot = ov.ret[5:-1] if ov.ret.startswith("list[") else ov.ret
                    if mode == "method" and rroot in ROOT_OF:
                        rr = ROOT_OF[rroot]
                        if ROOT_OF[owner_y] == "NeuralNetwork" and rr == "Layer":
                            present = "[self](const void *p) { for (const auto &l : self->get_layers()) if (rawRoot<opennn::Layer>(l) == p) return true; return false; }"
                        elif k == 0 and not ov.ret.startswith("list["):
                            present = "[self](const void *p) { return rawRoot<%s>(self->%s()) == p; }" % (Q(rr), name)
                    if getattr(ov, "rvocab", None):
                        expr = "%s(VOC_%s, %s)" % ("vocabValues" if ov.rvocab[1] else "vocabValue", ov.rvocab[0], expr)
                        body = "%s Value r = %s; %s%s return r;" % (keep_pre, expr, keep_post, keeps)
                    elif mode == "method":
                        body = "%s Ctx cx{a, selfObj, %s}; Value r = toV(cx, %s); %s%s return r;" % (keep_pre, present, expr, keep_post, keeps)
                    else:
                        body = "%s Ctx cx{a, nullptr, nullptr}; Value r = toV(cx, %s); %s return r;" % (keep_pre, expr, keep_post)
            lines.append("\t\tif (%s) { %s }" % (" && ".join(conds), body))
    return lines

def main():
    em = Emitter()
    cov = []  # (where, name, status, why)
    families = defaultdict(list)  # file -> code lines
    names_doc = {}
    regs = []
    # ---- classes
    for y in OBJ:
        a = CLASSES[api_name(y)]
        cls_ctx = api_name(y)
        parent = parent_of(y)
        own = a["methods"]
        # methods declared by this class only; inherited ones come through the parent class
        groups = group(y, own, SKIP_METHODS)
        code = []
        cy = cpp_name(y)
        root = ROOT_OF[y]
        code.append("\t{ // ---------------------------------------- %s" % y)
        code.append("\t\tClass &C = cls(\"%s\");" % y)
        if parent:
            pass
        ctors = []
        if not a["abstract"] and y not in ("Layer", "Loss", "Optimizer", "InputsSelection", "NeuronSelection"):
            cg = group(y, a["ctors"], {}, ctor=True)
            for nm, (b, s) in cg.items():
                for d, why in s:
                    cov.append((y, "constructor", "skipped", why, sig_of(d)))
                if b:
                    ctors = b
        if ctors:
            ps = merged_params(ctors)
            doc = DOCS.get(y, "A new %s." % y)
            code.append("\t\tC.ctor({%s}, %s, [=](Args &a) -> void * { try {" % (", ".join('{"%s%s", "%s"}' % (p["name"], "?" if p["opt"] else "", p["y"]) for p in ps), json.dumps(doc)))
            code.append("\t\tsize_t n = given(a);")
            code += emit_dispatch(em, y, y, ctors, "ctor", cls_ctx)
            code.append("\t\tthrow noMatch(a, \"OpenNN.%s\");" % y)
            code.append("\t\t} catch (const LangError &) { throw; } catch (const std::exception &e) { throw failure(a, \"OpenNN.%s\", e); } });" % y)
            for o in ctors: cov.append((y, "constructor", "bound", "", sig_of(o.decl)))
        for nm, (b, s) in groups.items():
            for d, why in s:
                cov.append((y, nm, "skipped", why, sig_of(d)))
            if not b: continue
            ps = merged_params(b)
            rets = []
            for o in b:
                if o.ret not in rets: rets.append(o.ret)
            doc = DOCS.get(y + "." + nm) or DOCS.get("*." + nm) or auto_doc(nm, rets[0])
            code.append("\t\tC.method(\"%s\", {%s}, %s, %s, [=](Args &a) -> Value { try {" % (ynm(nm), ", ".join('{"%s%s", "%s"}' % (p["name"], "?" if p["opt"] else "", p["y"]) for p in ps), json.dumps(" | ".join(rets)), json.dumps(doc)))
            fsuf = forms_suffix(ps, b)
            code.append("\t\tauto selfObj = objOf(a); auto *self = selfPtr<%s, %s>(a, selfObj); size_t n = given(a); (void)self;" % (cy, Q(root)))
            for i, kind in CHECKS.get(api_name(y) + "." + nm, []):
                c = CHECK_CODE[kind]
                code.append("\t\tif (a.has(%d)) { %s }" % (i, c % ((i, i) if c.count("%d") == 2 else i)))
            code += emit_dispatch(em, y, nm, b, "method", cls_ctx)
            code.append("\t\tthrow noMatch(a, \"OpenNN.%s.%s\");" % (y, ynm(nm)))
            code.append("\t\t} catch (const LangError &) { throw; } catch (const std::exception &e) { throw failure(a, \"OpenNN.%s.%s\", e); } })%s;" % (y, ynm(nm), fsuf))
            for o in b: cov.append((y, nm, "bound", "", sig_of(o.decl)))
        code.append("\t}")
        families[root].append("\n".join(code))
    # ---- free functions
    for hdr, short in FREE_HEADERS.items():
        groups = group(None, api["functions"].get(hdr, []), {})
        code = []
        for nm, (b, s) in groups.items():
            for d, why in s: cov.append((hdr, nm, "skipped", why, sig_of(d)))
            if not b: continue
            ps = merged_params(b)
            rets = []
            for o in b:
                if o.ret not in rets: rets.append(o.ret)
            doc = DOCS.get(nm) or auto_doc(nm, rets[0])
            code.append("\tm.fn(\"%s\", {%s}, %s, %s, [=](Args &a) -> Value { try {" % (ynm(nm), ", ".join('{"%s%s", "%s"}' % (p["name"], "?" if p["opt"] else "", p["y"]) for p in ps), json.dumps(" | ".join(rets)), json.dumps(doc)))
            fsuf = forms_suffix(ps, b)
            code.append("\t\tsize_t n = given(a);")
            code += emit_dispatch(em, None, nm, b, "function", None)
            code.append("\t\tthrow noMatch(a, \"OpenNN.%s\");" % nm)
            code.append("\t} catch (const LangError &) { throw; } catch (const std::exception &e) { throw failure(a, \"OpenNN.%s\", e); } })%s;" % (nm, fsuf))
            for o in b: cov.append((hdr, nm, "bound", "", sig_of(o.decl)))
        families["functions_" + short].append("\n".join(code))
    for hdr, fns in api["functions"].items():
        if hdr not in FREE_HEADERS:
            for f in fns: cov.append((hdr, f["name"], "skipped", "helper of the library's own code (tensor, string, layer registration)", sig_of(f)))
    for c, why in SKIP_CLASSES.items():
        if c in CLASSES:
            for mtd in CLASSES[c]["methods"]: cov.append((c, mtd["name"], "skipped", why, sig_of(mtd)))
    emit_files(families, em, cov)
    # coverage: one row per OpenNN declaration (a template layer bound as Dense2d and Dense3d counts once)
    seen, rows = set(), []
    for c in cov:
        key = (api_name(c[0]) if c[0] in OBJ else c[0], c[1], c[4])
        if key in seen: continue
        seen.add(key); rows.append(c)
    cov = rows
    bound = sum(1 for c in cov if c[2] == "bound")
    skipped = [c for c in cov if c[2] == "skipped"]
    with open(os.path.join(OUT, "coverage.txt"), "w") as f:
        f.write("OpenNN 8.0.1 public declarations: %d bound, %d skipped (one row per declaration; an overload is a declaration)\n\n" % (bound, len(skipped)))
        by = defaultdict(int)
        for c in skipped: by[c[3].split(" (")[0]] += 1
        f.write("skipped, by reason:\n")
        for k, v in sorted(by.items(), key=lambda x: -x[1]): f.write("  %4d  %s\n" % (v, k))
        f.write("\nevery skipped declaration:\n")
        for c in skipped: f.write("  %s.%s: %s\n" % (c[0], c[1], c[3]))
    print("bound %d, skipped %d" % (bound, len(skipped)))

def sig_of(d):
    return "(" + ", ".join(p["type"] for p in d.get("params", [])) + ")"

def field_ok(f, outer):
    yt, _ = ytype(f["type"], outer)
    return yt is not None and not f["name"].endswith("_device")

def emit_files(families, em, cov):
    D = ["// generated by gen/generate.py: declarations of the converters in gen.hpp (included before the templates)", "#pragma once", "namespace yopennn {"]
    H = ["// generated by gen/generate.py from OpenNN's headers: do not edit", "#pragma once", "namespace yopennn {"]
    # enums: the vocabularies, and for C++ enums the conversions (a member is its number in the list)
    for yname, doc, words, cppkey in ALL_ENUMS:
        H.append("inline const Vocab VOC_%s{%s, {%s}};" % (yname, json.dumps(yname), ", ".join(json.dumps(w) for w in words)))
    for e, vals in ENUMS.items():
        if e in ("Language",): continue
        D.append("Value toV(const Ctx &, opennn::%s v);\ntemplate <> struct From<opennn::%s>;" % (e, e))
        H.append("inline Value toV(const Ctx &, opennn::%s v) {" % e)
        H.append("\tswitch (v) {")
        for n, vname in enumerate(vals): H.append("\tcase opennn::%s::%s: return Value::Int(%d);" % (e, vname, n))
        H.append("\tdefault: return Value::Int(-1);\n\t}\n}")
        H.append("template <> struct From<opennn::%s> {\n\tstatic opennn::%s get(const Value &v, Args &a) {\n\t\tswitch (vocabIndex(v, a, VOC_%s)) {" % (e, e, ENUM_YNAME[e]))
        for n, vname in enumerate(vals): H.append("\t\tcase %d: return opennn::%s::%s;" % (n, e, vname))
        H.append("\t\tdefault: throw ValueError(\"OpenNN: not a member of %s\", a.line, a.col);\n\t\t}\n\t}\n};" % ENUM_YNAME[e])
    # dict structs
    for d in DICTS:
        c = CLASSES.get(d)
        if not c: continue
        outer = d.split("::")[0] if "::" in d else d
        fields = [f for f in c["fields"] if field_ok(f, outer)]
        D.append("Value toV(const Ctx &cx, const opennn::%s &s);\ntemplate <> struct From<opennn::%s>;" % (d, d))
        H.append("inline Value toV(const Ctx &cx, const opennn::%s &s) {" % d)
        H.append("\tValueMap m;")
        for f in fields:
            sv = STR_FIELDS.get((d, f["name"]))
            H.append("\tm[Value::String(\"%s\")] = %s;" % (f["name"], ("vocabValue(VOC_%s, s.%s)" % (sv, f["name"])) if sv else "toV(cx, s.%s)" % f["name"]))
        H.append("\treturn Value::Dict(m);\n}")
        H.append("template <> struct From<opennn::%s> {\n\tstatic opennn::%s get(const Value &v, Args &a) {" % (d, d))
        H.append("\t\tif (v.type != ValueType::DICT) throw TypeError(\"OpenNN: expected a dict for a %s\", a.line, a.col);" % d.split("::")[-1])
        H.append("\t\topennn::%s s{};\n\t\tfor (const auto &kv : static_cast<DictObject *>(v.ref.get())->items) {\n\t\t\tstd::string k = kv.first.type == ValueType::STRING ? kv.first.asString() : \"\";" % d)
        for f in fields:
            sv = STR_FIELDS.get((d, f["name"]))
            if sv: H.append("\t\t\tif (k == \"%s\") { s.%s = vocabWord(kv.second, a, VOC_%s); continue; }" % (f["name"], f["name"], sv))
            else: H.append("\t\t\tif (k == \"%s\") { s.%s = fromV<decltype(s.%s)>(kv.second, a); continue; }" % (f["name"], f["name"], f["name"]))
        H.append("\t\t\tthrow ValueError(\"OpenNN: a %s has no entry '\" + k + \"'\", a.line, a.col);\n\t\t}\n\t\treturn s;\n\t}\n};" % d.split("::")[-1])
    # object pointers: pick the y-- class from the dynamic type
    for root, members in FAMILIES.items():
        D.append("Value toV(const Ctx &cx, const opennn::%s *p);" % root)
        H.append("inline Value toV(const Ctx &cx, const opennn::%s *p) {" % root)
        H.append("\tif (!p) return Value::None();")
        order = sorted(members, key=lambda y: -depth(y))
        for y in order:
            if y == root: continue
            H.append("\tif (dynamic_cast<const %s *>(p)) return wrapObj(cx, p, classByName(\"%s\"), \"%s\");" % (cpp_name(y), y, root))
        H.append("\treturn wrapObj(cx, p, classByName(\"%s\"), \"%s\");\n}" % (root, root))
    H.append("extern const ymmlib::Type %s;" % ", ".join(em.types.values()) if em.types else "")
    H.append("void createClasses(ymmlib::Module &m);\nvoid registerEnums(ymmlib::Module &m);")
    for fam in families: H.append("void reg_%s(ymmlib::Module &m);" % fam)
    H.append("} // namespace yopennn")
    D.append("} // namespace yopennn")
    open(os.path.join(OUT, "gen_decl.hpp"), "w").write("\n".join(D) + "\n")
    open(os.path.join(OUT, "gen.hpp"), "w").write("\n".join(H) + "\n")
    # classes and the type table
    C = ["// generated by gen/generate.py: do not edit", "#include \"rt.hpp\"", "namespace yopennn {"]
    for y, tid in [(y, t) for y, t in em.types.items()]:
        C.append("const ymmlib::Type %s = ymmlib::parseType(%s);" % (tid, json.dumps(y)))
    C.append("void registerEnums(ymmlib::Module &m) {")
    for yname, doc, words, cppkey in ALL_ENUMS:
        C.append("\tm.enumeration(%s, %s, {%s});" % (json.dumps(yname), json.dumps(doc), ", ".join('{%s, %d}' % (json.dumps(usnake(w)), n) for n, w in enumerate(words))))
    C.append("}")
    C.append("void createClasses(ymmlib::Module &m) {")
    for y in OBJ:
        doc = DOCS.get(y + "#class", "An OpenNN %s." % cpp_name(y))
        C.append("\t{\n\t\tClass &c = m.cls(\"%s\", %s);" % (y, json.dumps(doc)))
        par = parent_of(y)
        if par: C.append("\t\tc.inherits(classByName(\"%s\"));" % par)
        else: C.append("\t\tc.resource(releaseObj);")
        C.append("\t\tsetClass(\"%s\", &c);\n\t}" % y)
    C.append("}\n} // namespace yopennn")
    open(os.path.join(OUT, "gen_classes.cpp"), "w").write("\n".join(C) + "\n")
    for fam, blocks in families.items():
        F = ["// generated by gen/generate.py: do not edit", "#include \"rt.hpp\"", "namespace yopennn {", "using namespace ymmlib;",
             "static Class &cls(const char *n) { return classByName(n); }", "void reg_%s(Module &m) {" % fam, "\t(void)m;"]
        F += blocks
        F.append("}\n} // namespace yopennn")
        open(os.path.join(OUT, "gen_%s.cpp" % fam), "w").write("\n".join(F) + "\n")
    open(os.path.join(OUT, "families.inc"), "w").write("".join("FAMILY(%s)\n" % f for f in families))

def depth(y):
    d, p = 0, parent_of(y)
    while p:
        d += 1; p = parent_of(p)
    return d

if __name__ == "__main__":
    main()
