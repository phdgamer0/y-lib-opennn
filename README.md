# OpenNN for y--

Neural networks for y--, on [OpenNN](https://www.opennn.net) 8.0.1. The binding is generated from OpenNN's own
headers, so it follows OpenNN's API: the same classes, the same method names (`get_samples_number`,
`split_samples_random`, `calculate_outputs`), and OpenNN's documentation applies.

**Coverage:** 1,108 of OpenNN's 1,542 public declarations are bound; `src_gen/coverage.txt` lists every one of the
other 434 with its reason. They are internal training-loop state, XML plumbing (use `save` and `load`), raw buffer
views, CUDA, the library's own string and tensor helpers, and 10 functions OpenNN declares but never defines.

- **Data:** `Dataset` (CSV files, roles, variable types, missing values, scaling, statistics, correlations, outliers),
  `TimeSeriesDataset`, `ImageDataset`, `LanguageDataset`.
- **Networks:** `NeuralNetwork` built from layers, and the ready-made `ApproximationNetwork`, `ClassificationNetwork`,
  `ForecastingNetwork`, `AutoAssociationNetwork`, `ImageClassificationNetwork`, `SimpleResNet`, `VGG16`,
  `TextClassificationNetwork`, `Transformer`.
- **Layers (19):** `Dense2d`, `Dense3d`, `Scaling2d/3d/4d`, `Unscaling`, `Bounding`, `Convolutional`, `Pooling`,
  `Pooling3d`, `Flatten2d/3d/4d`, `Recurrent`, `Embedding`, `MultiHeadAttention`, `Normalization3d`, `Addition3d/4d`.
- **Training:** `TrainingStrategy` with the losses `MeanSquaredError`, `NormalizedSquaredError`, `WeightedSquaredError`,
  `MinkowskiError`, `CrossEntropyError2d/3d` (L1, L2, elastic net regularization) and the optimizers
  `AdaptiveMomentEstimation`, `StochasticGradientDescent`, `QuasiNewtonMethod`, `LevenbergMarquardtAlgorithm`.
- **Testing:** `TestingAnalysis`: errors, goodness of fit, confusion matrices, ROC, lift and gain charts, binary and
  multiple classification tests.
- **Model selection:** `GrowingNeurons`, `GrowingInputs`, `GeneticAlgorithm`, `ModelSelection`.
- **More:** `ResponseOptimization` (constraints may be y-- functions), `ModelExpression` (a trained network as C,
  Python or JavaScript), `KMeans`, and functions for statistics, correlations, scaling, random numbers and images.

```ymm
import OpenNN

define function main(): {
    let data = OpenNN.Dataset("houses.csv", ",", true, false)
    data.set_variable_role("price", OpenNN.VariableRole.TARGET)
    data.split_samples_random(0.6, 0.2, 0.2)

    let net = OpenNN.ApproximationNetwork([data.get_features_number(OpenNN.VariableRole.INPUT)], [10], [1])
    let training = OpenNN.TrainingStrategy(net, data)
    training.set_loss(OpenNN.LossMethod.NORMALIZED_SQUARED_ERROR)
    training.set_optimization_algorithm(OpenNN.OptimizationAlgorithm.QUASI_NEWTON_METHOD)
    let results = training.train()
    println(results["loss"], results["stopping_condition"])

    let test = OpenNN.TestingAnalysis(net, data)
    println(test.perform_goodness_of_fit_analysis()[0]["determination"])
    println(net.calculate_outputs([[120.0, 3, 1990]]))
    net.save("houses_model.xml")
}
```

## Names and types

Every parameter has a name and a type, so `OpenNN.linear_correlation(%x = xs, %y = ys)` and `data.set_display(%display = false)` work and a strict program builds natively. Where overloads give different results (`calculate_outputs` of a list of samples or of a tensor), each form is described with its own result. A parameter that several overloads share can be skipped by name only at the end of the list.

## How values travel

| OpenNN | y-- |
|---|---|
| `Index`, `type` (float), `bool`, `string`, path | `int`, `float`, `bool`, `str` |
| `VectorR`, `MatrixR`, `Tensor3/4`, `Shape`, `vector<...>` | lists, nested lists |
| enums (`Separator`, `ConditionType`, ...), and the words OpenNN takes as strings (roles, activation functions, losses) | a y-- `Enum`: `OpenNN.Separator.COMMA`, `OpenNN.ConditionType.MINIMIZE`, `OpenNN.VariableRole.INPUT` |
| result structs (`TrainingResults`, `Descriptives`, `Correlation`, `Histogram`, `RocAnalysis`, ...) | dict of their fields |
| an argument OpenNN changes in place (`scale_minimum_maximum(MatrixR&, ...)`) | a list, changed in place |
| a `std::function` (a constraint) | a y-- function, called on the program's thread |

## Enums

Every fixed set of values is a y-- enum with UPPER_SNAKE members. OpenNN's C++ enums keep their names (`Separator`,
`MissingValuesMethod`, `RegularizationMethod`, `ConditionType`, `PoolingMethod`, `ProgrammingLanguage`, `VariableType`,
`DateFormat`, `Codification`, `BoundingMethod`; those that would clash are prefixed: `CorrelationMethod`,
`CorrelationForm`, `OptimizerStoppingCondition`, `InputsSelectionStoppingCondition`,
`NeuronSelectionStoppingCondition`). Where OpenNN takes a string that holds one of a fixed set of words, the binding
asks for a member instead: `VariableRole`, `SampleRole`, `Scaler`, `ActivationFunction`, `ConvolutionType`,
`LossMethod` (`set_loss`), `OptimizationAlgorithm` (`set_optimization_algorithm`), `InputsSelectionMethod` and
`NeuronsSelectionMethod` (`ModelSelection`). The methods that return such a word (`get_sample_role`,
`get_activation_function`, `get_scalers`, `Variable` dicts) return the member. A bad number is a `ValueError`.
Names that are not words of a fixed set stay strings: variable and layer names, file paths, separators written as a
character, `Optimizer.get_hardware_use`, `GeneticAlgorithm.set_initialization_method` (OpenNN checks neither).

OpenNN's proper names are written in lower case: `calculate_tukey_outliers`, `set_minkowski_parameter`,
`perform_kolmogorov_smirnov_analysis`.

## Objects and lifetime

- An object made in y-- is owned by y-- until it is given away: a layer passed to `add_layer` then belongs to the
  network, and passing it to a second network raises an error.
- An object taken from another (`training.get_loss()`, `net.get_layers()`) stays valid while its owner holds it. If
  the owner replaces it (`set_optimization_algorithm`, `set_inputs_selection`), the old object raises
  "was replaced or removed" instead of touching freed memory.
- An object given to another by reference (a dataset to a `TrainingStrategy`) is kept alive by the receiver.

## Checks the binding adds

OpenNN does not check most indexes and shapes; a bad one would read or write outside its memory. The binding checks
sample, variable, column, layer and bound indexes, counts that must be positive, list lengths that must match
(`set_variable_names`, `set_input_names`, `set_parameters`), and the input shape of `calculate_outputs`
(`CHECKS` in `gen/generate.py`). OpenNN's own exceptions become y-- errors (`ValueError`, `IndexError`,
`RuntimeError`). The five test programs run clean under AddressSanitizer.

## Changed from the first version

The old module had a small hand-written API (`NeuralNetwork(inputs, outputs, hidden, mode)`, `Dataset`, `Optimizer`
with `set_columns`, `get_weights`). It is replaced by OpenNN's own API; programs written for it must be rewritten.

## Building and testing

With `y---lang` and `y-lib-kit` next to this folder: `bash ../y-lib-kit/libtest.sh . ../y---lang` builds the library,
runs `tests/` on the VM, from `.ymc` and as a native executable, and writes `docs/` from the library's declarations.

To regenerate the binding after changing the generator or OpenNN's version:
`python3 gen/parse.py <opennn source>/opennn gen/api.json` and
`python3 gen/generate.py gen/api.json gen/docs.txt src_gen`. The build refuses a binding that calls an OpenNN
function declared without a definition.

## Known upstream behaviour

- OpenNN 8.0.1's `GrowingInputs` prints `[GI-DIAG]` debug lines, and the optimizers and `ResponseOptimization` print
  progress unless `set_display(false)` is called.
- Some setters accept an unknown name silently (`set_regularization_method("L7")`).
- Method doc lines are short and partly made from the method's name; OpenNN's documentation has the detail.

## Windows

OpenNN builds with Visual Studio. Its random numbers differ there: `std::normal_distribution` and the last bit of `std::uniform_real_distribution<float>` are not the same in the C++ library of Visual Studio as in libstdc++, so one seed trains other networks, and the genetic algorithm may pick another generation. On Windows the tests do not compare what OpenNN prints by itself while it runs, nor the number of genes (`tests/misc.ignore` and `tests/selection.ignore` list those lines; the library kit leaves them out there). The genes are checked for at least 1. On Linux and macOS the `.expected` files are compared whole.

## Code of other projects

The library file contains these projects on every system, linked statically. CMake downloads them.

- OpenNN 8.0.1, unchanged. GNU Lesser General Public License 3.0: [LICENSE.txt](https://github.com/Artelnics/opennn/blob/v8.0.1/LICENSE.txt). The LGPL lets you replace the OpenNN part: change the tag in `CMakeLists.txt` and build the library again.
- tinyxml2, which comes with OpenNN. zlib licence: [license_tinyxml2.pdf](https://github.com/Artelnics/opennn/blob/v8.0.1/license_tinyxml2.pdf) in the OpenNN source.
- Eigen 3.4.0 (header-only). Mostly the Mozilla Public License 2.0: [COPYING.MPL2](https://gitlab.com/libeigen/eigen/-/blob/3.4.0/COPYING.MPL2). Some files are under BSD or LGPL terms: [COPYING.README](https://gitlab.com/libeigen/eigen/-/blob/3.4.0/COPYING.README).
