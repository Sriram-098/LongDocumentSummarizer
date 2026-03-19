# coding=utf-8
# Copyright 2026 The TensorFlow Datasets Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""BIGPATENT Dataset."""

import json
import os
import re

from etils import epath
import tensorflow_datasets.public_api as tfds

# Raw data provided by Eva Sharma (evasharma@ccs.neu.edu).
_URL = "https://drive.google.com/uc?export=download&id=1mwH7eSh1kNci31xduR4Da_XcmTE8B8C3"
_DOCUMENT = "description"
_SUMMARY = "abstract"

_CPC_DESCRIPTION = {
    "a": "Human Necessities",
    "b": "Performing Operations; Transporting",
    "c": "Chemistry; Metallurgy",
    "d": "Textiles; Paper",
    "e": "Fixed Constructions",
    "f": "Mechanical Engineering; Lightning; Heating; Weapons; Blasting",
    "g": "Physics",
    "h": "Electricity",
    "y": "General tagging of new or cross-sectional technology",
}


class BigPatentConfig(tfds.core.BuilderConfig):
    """BuilderConfig for BigPatent."""

    def __init__(self, *, cpc_codes=None, **kwargs):
        super(BigPatentConfig, self).__init__(
            version=tfds.core.Version("2.1.2"),
            supported_versions=[
                tfds.core.Version("1.0.0"),
                tfds.core.Version("2.0.0"),
            ],
            release_notes={
                "2.1.2": "Fix update to cased raw strings.",
                "2.0.0": "Update to use cased raw strings",
                "1.0.0": "lower cased tokenized words",
            },
            **kwargs,
        )
        self.cpc_codes = cpc_codes


class Builder(tfds.core.BeamBasedBuilder):
    """BigPatent datasets."""

    BUILDER_CONFIGS = [
        BigPatentConfig(
            cpc_codes="*",
            name="all",
            description="Patents under all categories.",
        ),
    ] + [
        BigPatentConfig(
            cpc_codes=k,
            name=k,
            description=(
                "Patents under Cooperative Patent Classification (CPC)"
                "{0}: {1}".format(k, v)
            ),
        )
        for k, v in sorted(_CPC_DESCRIPTION.items())
    ]

    def _info(self):
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {_DOCUMENT: tfds.features.Text(), _SUMMARY: tfds.features.Text()}
            ),
            supervised_keys=(_DOCUMENT, _SUMMARY),
            homepage="https://evasharma.github.io/bigpatent/",
        )

    def _split_generators(self, dl_manager):
        dl_path = dl_manager.download_and_extract(_URL)
        split_types = ["train", "val", "test"]
        extract_paths = dl_manager.extract(
            {
                k: os.path.join(dl_path, "bigPatentDataNonTokenized", k + ".tar.gz")
                for k in split_types
            }
        )
        extract_paths = {k: os.path.join(extract_paths[k], k) for k in split_types}
        return [
            tfds.core.SplitGenerator(
                name=tfds.Split.TRAIN,
                gen_kwargs={"path": extract_paths["train"]},
            ),
            tfds.core.SplitGenerator(
                name=tfds.Split.VALIDATION,
                gen_kwargs={"path": extract_paths["val"]},
            ),
            tfds.core.SplitGenerator(
                name=tfds.Split.TEST,
                gen_kwargs={"path": extract_paths["test"]},
            ),
        ]

    def _build_pcollection(self, pipeline, path=None):
        beam = tfds.core.lazy_imports.apache_beam

        def _process_example(row):
            json_obj = json.loads(row)
            yield json_obj["publication_number"], {
                _DOCUMENT: _bigpatent_clean_description(json_obj[_DOCUMENT]),
                _SUMMARY: _bigpatent_clean_abstract(json_obj[_SUMMARY]),
            }

        file_pattern = os.path.join(path, self.builder_config.cpc_codes, "*")
        return (
            pipeline
            | "ReadTextIO" >> beam.io.textio.ReadFromText(file_pattern)
            | beam.FlatMap(_process_example)
        )


# --- Preprocessing helpers (provided by Eva Sharma, evasharma@ccs.neu.edu) ---

_FIG_EXP1 = re.compile(r"(FIG.)\s+(\d)(,*)\s*(\d*)")
_FIG_EXP2 = re.compile(r"(FIGS.)\s+(\d)(,*)\s*(\d*)")
_FIG_EXP3 = re.compile(r"(FIGURE)\s+(\d)(,*)\s*(\d*)")
_LINE_NUM_EXP = re.compile(r"\[(\d+)\]")
_NON_EMPTY_LINES = re.compile(r"^\s*\[(\d+)\]")
_TABLE_HEADER = re.compile(r"^(\s*)TABLE\s+\d+(\s+(.*))?$")
_ENGLISH_WORDS = None


def _get_english_words():
    global _ENGLISH_WORDS
    if not _ENGLISH_WORDS:
        nltk = tfds.core.lazy_imports.nltk
        resource_path = epath.resource_path(nltk)
        data_path = os.fspath(resource_path / "nltk_data/corpora/words/en")
        word_list = nltk.data.load(data_path, format="raw").decode("utf-8")
        _ENGLISH_WORDS = frozenset(word_list.split("\n"))
    return _ENGLISH_WORDS


def _remove_excessive_whitespace(text):
    return " ".join([w for w in text.split(" ") if w])


def _bigpatent_clean_abstract(text):
    text = re.sub(r"[\(\{\[].*?[\}\)\]]", "", text).strip()
    text = _remove_excessive_whitespace(text)
    return text


def _bigpatent_remove_referenecs(text):
    text = _FIG_EXP1.sub(r"FIG\2 ", text)
    text = _FIG_EXP2.sub(r"FIG\2 ", text)
    text = _FIG_EXP3.sub(r"FIG\2 ", text)
    return text


def _bigpatent_get_list_of_non_empty_lines(text):
    return [
        _NON_EMPTY_LINES.sub("", s).strip()
        for s in text.strip().splitlines(True)
        if s.strip()
    ]


def _bigpatent_remove_tables(sentences):
    new_sentences = []
    i = 0
    table_start = 0
    while i < len(sentences):
        sentence = sentences[i]
        if table_start == 0:
            if _TABLE_HEADER.match(sentence):
                table_start = 1
            else:
                new_sentences.append(sentence)
        elif table_start == 1:
            words = sentence.strip("\t").split(" ")
            num_eng = 0
            for w in words:
                if not w.isalpha():
                    continue
                if w in _get_english_words():
                    num_eng += 1
            if num_eng > 20:
                table_start = 0
                new_sentences.append(sentence)
                break
        i += 1
    return new_sentences


def _bigpatent_remove_lines_with_less_words(sentences):
    return [s for s in sentences if len(set(s.split(" "))) > 10]


def _bigpatent_clean_description(text):
    sentences = _bigpatent_get_list_of_non_empty_lines(text)
    sentences = _bigpatent_remove_tables(sentences)
    sentences = _bigpatent_remove_lines_with_less_words(sentences)
    text = "\n".join(sentences)
    text = _bigpatent_remove_referenecs(text)
    text = _remove_excessive_whitespace(text)
    return text
