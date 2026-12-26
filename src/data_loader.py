# Copyright (c) 2025 Nikkei Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError


class DataLoader:
    """Data loader class"""

    # Allowed file extensions
    ALLOWED_EXTENSIONS = {".csv", ".json", ".jsonl", ".parquet"}

    def __init__(
        self,
        data_path: str | Path | None = None,
        data_format: str = "csv",
        text_column: str = "text",
        label_column: str | None = "label",
        group_column: str | None = None,
        dataset_config_name: str | None = None,
        split: str = "train",
        token: str | None = None,
    ) -> None:
        """Initialize the data loader

        Args:
            data_path: Path to the data (file or directory, or dataset name for huggingface format)
            data_format: Data format ("csv", "jsonl", "json", "parquet", "huggingface")
            text_column: Name of the text column
            label_column: Name of the label column, or None for unlabeled audit mode
            group_column: Optional column identifying document/group membership
            dataset_config_name: Optional Hugging Face dataset configuration/subset name
            split: Hugging Face dataset split to load (default: "train")
            token: Optional Hugging Face access token
        """
        self.text_column = text_column
        self.label_column = label_column
        self.group_column = group_column
        self.dataset_config_name = dataset_config_name
        self.split = split
        self.token = token
        self.data: pd.DataFrame | None = None

        # Load data (only if data_path is specified)
        if data_path is not None:
            logging.info(
                f"Loading data (data_path={data_path}, data_format={data_format})..."
            )
            self.data = self._load_data(data_path, data_format)

    def get_groups(self) -> list[str | None] | None:
        """Return group identifiers for each sample when ``group_column`` is configured."""
        if not self.group_column:
            return None
        if self.data is None:
            raise ValueError("Data is not loaded.")
        if self.group_column not in self.data.columns:
            raise ValueError(
                f"Group column '{self.group_column}' not found in data. "
                "Check data.group_column in your config."
            )
        return [
            None if pd.isna(val) else str(val)
            for val in self.data[self.group_column].tolist()
        ]

    def _load_huggingface_dataset(self, dataset_name: str) -> pd.DataFrame:
        """Load a generic Hugging Face dataset as a DataFrame."""
        if not dataset_name or not dataset_name.strip():
            raise ValueError(
                "data_path must specify a non-empty Hugging Face dataset ID."
            )

        load_kwargs: dict[str, Any] = {"split": self.split}
        if self.token:
            load_kwargs["token"] = self.token

        if self.dataset_config_name:
            dataset = load_dataset(
                dataset_name, self.dataset_config_name, **load_kwargs
            )
        else:
            dataset = load_dataset(dataset_name, **load_kwargs)

        return dataset.to_pandas()

    def _load_data(
        self, data_path: str | Path | None, data_format: str
    ) -> pd.DataFrame:
        """Load data

        Args:
            data_path: Path to the data (dataset name for huggingface format)
            data_format: Data format

        Returns:
            DataFrame
        """
        if not data_path:
            raise ValueError("data_path must be provided")

        if data_format == "huggingface":
            return self._load_huggingface_dataset(str(data_path))

        data_path = Path(data_path)

        # Validate file extension
        self._validate_file_extension(data_path)

        if not data_path.exists():
            raise FileNotFoundError(
                f"Data file '{data_path}' was not found. Check data.data_path in your config."
            )

        if data_format == "csv":
            return pd.read_csv(data_path)
        elif data_format == "jsonl":
            return pd.read_json(data_path, lines=True)
        elif data_format == "json":
            return pd.read_json(data_path)
        elif data_format == "parquet":
            return pd.read_parquet(data_path)
        else:
            raise ValueError(f"Unsupported data format: {data_format}")

    def get_data(
        self, text_length: int | None = None
    ) -> tuple[list[str], list[int] | None]:
        """Get data

        Args:
            text_length: Number of words to split (if None, no split)

        Returns:
            texts: List of texts
            labels: List of labels, or None when label_column is None (audit mode)
        """
        if self.data is None:
            raise ValueError(
                "Data is not loaded. Use DataLoader(data_path=...), "
                "DataLoader.load_wikimia(), or DataLoader.load_mimir()."
            )

        required_columns = [self.text_column]
        if self.label_column is not None:
            required_columns.append(self.label_column)

        missing_columns = sorted(
            {col for col in required_columns if col not in self.data.columns}
        )
        if missing_columns:
            column_list = "', '".join(missing_columns)
            column_label = "Column" if len(missing_columns) == 1 else "Columns"
            raise ValueError(
                f"{column_label} '{column_list}' not found in data. "
                "Check data.text_column and data.label_column in your config."
            )

        if pd.isna(self.data[self.text_column]).any():
            raise ValueError(
                f"Missing values found in text column '{self.text_column}'. "
                "Remove or fill missing texts before running Fast-MIA."
            )

        raw_texts = [str(text) for text in self.data[self.text_column].tolist()]
        if text_length:
            texts = [" ".join(text.split()[:text_length]) for text in raw_texts]
        else:
            texts = raw_texts

        if self.label_column is None:
            return texts, None

        labels = self.data[self.label_column].tolist()
        return texts, labels

    @staticmethod
    def load_wikimia(text_length: int) -> "DataLoader":
        """Load WikiMIA dataset with specified text length

        Args:
            text_length: Text length (one of 32, 64, 128, 256)

        Returns:
            DataLoader instance
        """
        allowed_lengths = {32, 64, 128, 256}
        if text_length not in allowed_lengths:
            raise ValueError(
                "WikiMIA dataset supports text_length values of "
                "32, 64, 128, or 256. "
                f"Received '{text_length}'. Update data.text_length in your config."
            )

        logging.info(f"Loading WikiMIA dataset (text_length={text_length})...")
        dataset = load_dataset("swj0419/WikiMIA", split=f"WikiMIA_length{text_length}")
        df = dataset.to_pandas()

        # Initialize DataLoader without loading data
        loader = DataLoader(data_path=None)
        loader.data = df
        loader.text_column = "input"
        loader.label_column = "label"

        return loader

    @staticmethod
    def load_mimir(data_path: str, token: str) -> "DataLoader":
        """Load Mimir dataset with fixed text length constraints

        Args:
            data_path: Path to the data (dataset name for huggingface format)
            token: Hugging Face token

        Returns:
            DataLoader instance
        """
        if not token:
            raise ValueError(
                "Hugging Face token is required to load the Mimir dataset. "
                "Set the HUGGINGFACE_TOKEN environment variable (see docs/how-to-use.md)."
            )

        mimir_domains = {
            "ax": "arxiv",
            "dm": "dm_mathematics",
            "gh": "github",
            "hn": "hackernews",
            "pc": "pile_cc",
            "pm": "pubmed_central",
            "we": "wikipedia_(en)",
            "fp": "full_pile",
            "c4": "c4",
            "ta": "temporal_arxiv",
            "tw": "temporal_wiki",
        }
        temporal_arxiv_subsets = (
            "2020_08",
            "2021_01",
            "2021_06",
            "2022_01",
            "2022_06",
            "2023_01",
            "2023_06",
        )
        mimir_ngrams = {
            "702": "ngram_7_0.2",
            "1302": "ngram_13_0.2",
            "1308": "ngram_13_0.8",
            "none": "none",
            **{subset.replace("_", ""): subset for subset in temporal_arxiv_subsets},
            **{subset: subset for subset in temporal_arxiv_subsets},
        }

        elements = data_path.split("_")
        if (
            len(elements) == 4
            and len(elements[2]) == 4
            and len(elements[3]) == 2
            and elements[2].isdigit()
            and elements[3].isdigit()
        ):
            dataset_name, domain_key = elements[0], elements[1]
            ngram_key = f"{elements[2]}_{elements[3]}"
        elif len(elements) == 3:
            dataset_name, domain_key, ngram_key = elements
        else:
            raise ValueError(
                "Mimir dataset path must be in the format 'iamgroot42/mimir_{domain}_{ngram}'. "
                f"Received '{data_path}'."
            )

        if domain_key not in mimir_domains:
            raise ValueError(
                f"Invalid Mimir domain code '{domain_key}'. Supported domains: "
                + ", ".join(sorted(mimir_domains.keys()))
            )

        if ngram_key not in mimir_ngrams:
            raise ValueError(
                f"Invalid Mimir ngram code '{ngram_key}'. Supported ngrams: "
                + ", ".join(sorted(mimir_ngrams.keys()))
            )

        domain = mimir_domains[domain_key]
        ngram = mimir_ngrams[ngram_key]

        logging.info(
            f"Loading Mimir dataset (dataset_name={dataset_name}, domain={domain}, ngram={ngram})..."
        )
        # datasets>=4.0 removed support for remote dataset builder scripts
        # (mimir.py / trust_remote_code=True). Download the member/non-member
        # JSONL files directly from the Hub and pair them identically to
        # MimirDataset._generate_examples (zip over train and test splits).
        parent_dir = (
            "cache_100_200_10000_512"
            if domain == "full_pile"
            else "cache_100_200_1000_512"
        )
        suffix = f"_{ngram}" if ngram != "none" else ""
        member_filename = f"{parent_dir}/train/{domain}{suffix}.jsonl"
        nonmember_filename = f"{parent_dir}/test/{domain}{suffix}.jsonl"

        try:
            member_path = Path(
                hf_hub_download(
                    repo_id=dataset_name,
                    filename=member_filename,
                    repo_type="dataset",
                    token=token,
                )
            )
            nonmember_path = Path(
                hf_hub_download(
                    repo_id=dataset_name,
                    filename=nonmember_filename,
                    repo_type="dataset",
                    token=token,
                )
            )
        except EntryNotFoundError as exc:
            raise ValueError(
                f"Mimir split '{ngram}' is not available for domain '{domain}' "
                f"in dataset '{dataset_name}'."
            ) from exc

        raw_members = DataLoader._read_mimir_jsonl(member_path)
        raw_nonmembers = DataLoader._read_mimir_jsonl(nonmember_path)
        pair_count = min(len(raw_members), len(raw_nonmembers))
        member_texts = raw_members[:pair_count]
        nonmember_texts = raw_nonmembers[:pair_count]
        df = pd.DataFrame(
            {
                "input": member_texts + nonmember_texts,
                "label": [1] * len(member_texts) + [0] * len(nonmember_texts),
            }
        )

        # Initialize DataLoader without loading data
        loader = DataLoader(data_path=None)
        loader.data = df
        loader.text_column = "input"
        loader.label_column = "label"

        return loader

    @staticmethod
    def _read_mimir_jsonl(file_path: Path) -> list[str]:
        """Read a Mimir JSONL split file containing one JSON string per line."""
        texts: list[str] = []
        with file_path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, str):
                    raise ValueError(
                        f"Expected JSON string at line {line_no} of '{file_path}', "
                        f"got {type(item).__name__}."
                    )
                texts.append(item)
        return texts

    def _validate_file_extension(self, data_path: Path) -> None:
        """Validate file extension

        Args:
            data_path: Path to the file to validate

        Raises:
            ValueError: Unsupported file extension
        """
        file_extension = data_path.suffix.lower()
        if file_extension not in self.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {file_extension}. "
                f"Allowed extensions are: {', '.join(sorted(self.ALLOWED_EXTENSIONS))}"
            )
