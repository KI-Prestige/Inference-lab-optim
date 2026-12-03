# engines/vllm

`smoke_test.py` is bundled in `notebooks/01_Model_Inference_Baseline.ipynb`. Run the notebook in standard Colab to use the native Drive mount. With a mounted Drive and the source tree available on a Colab GPU runtime, the standalone entry point is:

```sh
python engines/vllm/smoke_test.py --drive /content/drive/MyDrive/inference-lab
```

The experiment saves local and Drive artifacts under `results/model_inference_smoke/<run_id>/`. See `docs/NEXT_EXPERIMENT.md` for the serving benchmark.
