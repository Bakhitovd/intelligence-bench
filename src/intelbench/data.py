"""Fetch the exact dataset and prompt revisions used by the initial protocol."""

import csv
import hashlib
from io import BytesIO
from pathlib import Path
import random
from string import ascii_uppercase
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx
import pyarrow.parquet as parquet
import yaml

from .core import AIRLINE, COUNTS, GPQA, GSM8K, digest, lock

GSM_REVISION = "740312add88f781978c0658806c59bc2815b9866"
RECIPE_REVISION = "b315ef3b05176acc9732bb7fdec116abe1ecc476"
GPQA_REVISION = "56686c06f5e19865c153de0fdb11be3890014df7"
TAU_REVISION = "17e07b1da2bbc0cadfddeea36412686e0604127b"
TAU_URL = "https://github.com/sierra-research/tau2-bench.git"
TEXT_FILES = {
    GSM8K: {
        "test.parquet": (
            f"https://huggingface.co/datasets/openai/gsm8k/resolve/{GSM_REVISION}/main/test-00000-of-00001.parquet",
            "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
        ),
        "gsm8k-cot.yaml": (
            f"https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/{RECIPE_REVISION}/lm_eval/tasks/gsm8k/gsm8k-cot.yaml",
            "57868b36d0f99506bcede37d3f8f8ef8f620f9d83d660811bb6a17589a4e4d3e",
        ),
    },
    GPQA: {
        "gpqa_diamond.csv": (
            f"https://raw.githubusercontent.com/idavidrein/gpqa/{GPQA_REVISION}/dataset.zip",
            "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
        ),
    },
}
TAU_DATA = Path("data/tau2/domains/airline")
AUDIO = Path("src/tau2/voice/utils/audio_io.py")
TAU_FILES = {
    str(TAU_DATA / "tasks.json"): "ccd8ba737b4cc371415af70151187788f728d6108d0916e73bb4317b40542052",
    str(TAU_DATA / "split_tasks.json"): "b22ced4d9a9850ac9aea31c53bdcb6d6009058140bd9acc7db37c1d36222ba8b",
    str(TAU_DATA / "db.json"): "1af9fea6e03ca7ca15a22bb3fcaf3e351393e3fc9070b6777947da8996f7531b",
    str(TAU_DATA / "policy.md"): "10dc0525421521208be39cee235bba84a16e2bcba9899eb93d92cd81d2f62fc4",
    str(AUDIO): "f0680cd4b9d581df2536b286931f417e70e5d82ae64081a4b1c2e0b83ce46331",
}
SOURCES = {
    GSM8K: {"dataset_revision": GSM_REVISION, "recipe_revision": RECIPE_REVISION},
    GPQA: {"dataset_revision": GPQA_REVISION, "choice_order_seed": 42},
    AIRLINE: {"harness_revision": TAU_REVISION, "split": "base", "trials": 1, "files": TAU_FILES},
}


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], text=True, capture_output=True, check=True).stdout.strip()


def validate(cache, suite):
    root = cache / suite
    files = TAU_FILES if suite == AIRLINE else {name: sha for name, (_, sha) in TEXT_FILES[suite].items()}
    for name, expected in files.items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed input {path}. Run intelbench prepare --suite {suite}.")
    if suite == AIRLINE:
        if git(root, "rev-parse", "HEAD") != TAU_REVISION or git(
            root, "diff", "--name-only", "HEAD"
        ) != str(AUDIO) or git(root, "ls-files", "--others", "--exclude-standard"):
            raise ValueError("Airline needs the pinned checkout with only the text-mode patch")
    return {**SOURCES[suite], "files": files}


def prepare(cache, suite):
    root = cache / suite
    cache.mkdir(parents=True, exist_ok=True)
    with lock(cache / f".{suite}.prepare.lock"):
        if suite == AIRLINE:
            if not root.exists():
                prepare_airline(cache, root)
        else:
            root.mkdir(exist_ok=True)
            for name, (url, expected) in TEXT_FILES[suite].items():
                path = root / name
                if path.is_file() and digest(path) == expected:
                    continue
                with httpx.Client(follow_redirects=True, timeout=60) as client:
                    response = client.get(url)
                    response.raise_for_status()
                content = response.content
                if suite == GPQA:
                    archive_sha = "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc"
                    if hashlib.sha256(content).hexdigest() != archive_sha:
                        raise ValueError("GPQA release digest mismatch")
                    with ZipFile(BytesIO(content)) as archive:
                        # The upstream README publishes this password for research use.
                        content = archive.read("dataset/gpqa_diamond.csv", pwd=b"deserted-untie-orchid")
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError(f"Dataset digest mismatch for {name}")
                tmp = path.with_suffix(".download")
                tmp.write_bytes(content)
                tmp.replace(path)
        return validate(cache, suite)


def prepare_airline(cache, destination):
    with TemporaryDirectory(dir=cache) as directory:
        source = Path(directory) / "checkout"
        source.mkdir()
        git(source, "init", "-q")
        git(source, "remote", "add", "origin", TAU_URL)
        git(source, "sparse-checkout", "set", "src", str(TAU_DATA), "data/tau2/user_simulator")
        git(source, "fetch", "--depth=1", "--filter=blob:none", "origin", TAU_REVISION)
        git(source, "checkout", "--detach", "FETCH_HEAD")
        # At this pin the text runner imports the audio module during startup.
        path = source / AUDIO
        text = path.read_text()
        text = text.replace("\nimport pyaudio\n", "\n", 1)
        text = text.replace("    p = pyaudio.PyAudio()", "    import pyaudio\n\n    p = pyaudio.PyAudio()", 1)
        path.write_text(text)
        if digest(path) != TAU_FILES[str(AUDIO)]:
            raise ValueError("Unexpected text-mode compatibility patch result")
        source.rename(destination)


def text_cases(cache, suite):
    base = cache / suite
    if suite == GSM8K:
        recipe = yaml.safe_load((base / "gsm8k-cot.yaml").read_text())
        examples = recipe["fewshot_config"]["samples"]
        demonstrations = "\n\n".join(f"Q: {sample['question']}\nA: {sample['target']}" for sample in examples)
        rows = parquet.read_table(base / "test.parquet").to_pylist()
        cases = [
            (str(i), f"{demonstrations}\n\nQ: {row['question']}\nA:", row["answer"].rsplit("####", 1)[1].strip())
            for i, row in enumerate(rows)
        ]
    else:
        recipe = None
        rng = random.Random(SOURCES[GPQA]["choice_order_seed"])
        cases = []
        with (base / "gpqa_diamond.csv").open(newline="") as handle:
            for i, row in enumerate(csv.DictReader(handle)):
                options = [row["Correct Answer"]] + [row[f"Incorrect Answer {n}"] for n in range(1, 4)]
                order = list(range(4))
                rng.shuffle(order)
                choices = "\n".join(f"{ascii_uppercase[k]}. {options[j]}" for k, j in enumerate(order))
                prompt = f"{row['Question']}\n{choices}\nRespond with 'The answer is (X)' at the end."
                cases.append((str(i), prompt, ascii_uppercase[order.index(0)]))
    if len(cases) != COUNTS[suite]:
        raise ValueError(f"Unexpected case count for {suite}")
    return cases, recipe
