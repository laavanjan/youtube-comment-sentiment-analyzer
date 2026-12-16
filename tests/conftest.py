# On Windows, onnxruntime crashes if pyarrow's older msvcp140.dll is loaded first (pandas loads
# pyarrow). pytest imports this file before any test module, so load onnxruntime here first.
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass
