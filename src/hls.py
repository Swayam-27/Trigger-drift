"""Turn a trained Keras model into C++ with hls4ml and run that C++.

compile() needs Linux with g++, so this runs on Kaggle, not on Windows.
We never call build(): that is the hardware synthesis step we skip.
"""

import numpy as np
from hls4ml.converters import convert_from_keras_model


def convert_and_compile(model, output_dir):
    """Write the C++ project to output_dir and compile it.

    For HGQ2 models the number formats come from the model itself, so the C++
    should give the same numbers as Keras, rounding and overflow included.
    """
    hls_model = convert_from_keras_model(model, output_dir=str(output_dir),
                                         backend="Vitis", io_type="io_parallel")
    hls_model.compile()
    return hls_model


def predict_hls(hls_model, X_scaled):
    """Run the compiled C++. It needs a contiguous float32 array."""
    return hls_model.predict(np.ascontiguousarray(X_scaled, dtype=np.float32))
