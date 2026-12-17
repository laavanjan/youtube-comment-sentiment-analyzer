# On Windows, onnxruntime crashes if pyarrow's older msvcp140.dll is loaded first (pandas loads
# pyarrow). pytest imports this file before any test module, so load onnxruntime here first.
try:
    import onnxruntime  # noqa: F401
except ImportError:
    pass

# The API reads .env when imported, and settings already in the environment win over .env. Fix
# the ones the tests depend on, so a developer's own .env (an ONNX backend, a real YouTube key)
# doesn't change what the tests check.
import os

os.environ.update({"SENTIMENT_BACKEND": "lightgbm", "YOUTUBE_API_KEY": "", "TRUST_PROXY": "0"})
