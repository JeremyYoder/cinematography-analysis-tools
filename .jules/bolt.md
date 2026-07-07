## 2024-07-07 - Refactored Tests

**Learning:** When dealing with legacy tests for deleted code (like test_get_preds.py), it is acceptable to migrate them into `src/tests` to cover the new equivalents (like src/cinematography_tools/predict.py) and drop the old tests. This is a crucial step in maintaining Code Health when replacing legacy scripts with proper PyTorch modules.
**Action:** When updating tests, ensure `PYTHONPATH=src` is passed to pytest to test local code changes, and clean up the old root-level legacy tests.
