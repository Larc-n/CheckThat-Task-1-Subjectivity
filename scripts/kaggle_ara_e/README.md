# Kaggle E3–E5 run

One private dataset and one GPU script kernel run the three new Arabic
experiments.

## Build the bundle

```bash
python scripts/kaggle_ara_e/build_bundle.py --out /tmp/ara_e/ara_e_bundle.zip
mkdir -p /tmp/ara_e/dataset
cp /tmp/ara_e/ara_e_bundle.zip /tmp/ara_e/dataset/
cp scripts/kaggle_ara_e/dataset-metadata.json /tmp/ara_e/dataset/
```

## Upload the dataset

```bash
kaggle datasets create -p /tmp/ara_e/dataset -r zip
kaggle datasets status danarfthr/checkthat-ara-e-bundle
```

For a code change, rebuild the zip and run:

```bash
kaggle datasets version -p /tmp/ara_e/dataset -m "E3-E5 code update"
```

## Run the kernel

```bash
mkdir -p /tmp/ara_e/kernel
cp scripts/kaggle_ara_e/run.py /tmp/ara_e/kernel/
cp scripts/kaggle_ara_e/kernel-metadata.json /tmp/ara_e/kernel/
kaggle kernels push -p /tmp/ara_e/kernel -t 10800 --accelerator NvidiaTeslaT4
kaggle kernels logs danarfthr/checkthat-arabic-e -f
```

Kaggle mounts the dataset contents directly under `/kaggle/input`; `run.py`
finds `src/ara` and copies the repo to `/kaggle/working/repo`. The script runs a
one-fold smoke gate for E3/E4/E5 before the full 5-fold runs. It writes only OOF
files, split predictions, summaries, histories, and the sentiment cache to
`/kaggle/working/results`; checkpoints stay under `/kaggle/temp`.

## Download results

```bash
mkdir -p /tmp/ara_e/out
kaggle kernels output danarfthr/checkthat-arabic-e -p /tmp/ara_e/out -o
unzip -o /tmp/ara_e/out/ara_e_results.zip -d artifacts/ara
python scripts/score_e_ara.py
python scripts/export_outputs_ara.py
```
